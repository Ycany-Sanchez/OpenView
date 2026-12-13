"""OpenCV retinal fundus preprocessing pipeline and visual stage serialization."""

from __future__ import annotations

import base64
from dataclasses import dataclass

import cv2
import numpy as np

from opensight.config import VisionConfig
from opensight.vision.quality import QualityAssessment, RetinalROI, detect_retinal_roi


@dataclass(frozen=True)
class PreprocessedFundus:
    original_bgr: np.ndarray
    roi_overlay_bgr: np.ndarray
    cropped_bgr: np.ndarray
    cropped_mask: np.ndarray
    eroded_mask: np.ndarray
    green_clahe: np.ndarray
    normalized_bgr: np.ndarray


def _draw_roi_overlay(image_bgr: np.ndarray, roi: RetinalROI, framing_passed: bool) -> np.ndarray:
    """Render an inspection overlay showing the detected retinal FOV contour and bounding box."""
    overlay = image_bgr.copy()
    h, w = overlay.shape[:2]
    stroke = max(2, int(round(min(h, w) / 220)))

    # Crisp sky-cyan for passing framing, warm amber-coral for flagged framing
    accent = (232, 198, 112) if framing_passed else (82, 134, 240)
    box_color = (180, 152, 92) if framing_passed else (68, 102, 210)

    if roi.found:
        contours, _ = cv2.findContours(roi.mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, accent, stroke, lineType=cv2.LINE_AA)

        cx, cy, radius = roi.circle
        cv2.circle(
            overlay,
            (int(round(cx)), int(round(cy))),
            int(round(radius)),
            accent,
            max(1, stroke // 2),
            lineType=cv2.LINE_AA,
        )

        # Subtle center crosshair
        cxi, cyi = int(round(cx)), int(round(cy))
        arm = max(6, int(round(min(h, w) * 0.018)))
        cv2.line(overlay, (cxi - arm, cyi), (cxi + arm, cyi), accent, 1, lineType=cv2.LINE_AA)
        cv2.line(overlay, (cxi, cyi - arm), (cxi, cyi + arm), accent, 1, lineType=cv2.LINE_AA)

        x, y, bw, bh = roi.bbox
        cv2.rectangle(overlay, (x, y), (x + bw, y + bh), box_color, 1, lineType=cv2.LINE_AA)

    return overlay


def _crop_and_canonicalize(
    image_bgr: np.ndarray,
    roi: RetinalROI,
    target_size: int,
    rim_erosion_px: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Crop around retinal FOV, letterbox to square, resize to canonical size, and build masks."""
    h, w = image_bgr.shape[:2]
    if roi.found:
        x, y, bw, bh = roi.bbox
        pad = int(round(max(bw, bh) * 0.03))
        x0 = max(0, x - pad)
        y0 = max(0, y - pad)
        x1 = min(w, x + bw + pad)
        y1 = min(h, y + bh + pad)
        crop_img = image_bgr[y0:y1, x0:x1]
        crop_mask = roi.mask[y0:y1, x0:x1]
    else:
        crop_img = image_bgr
        crop_mask = roi.mask

    ch, cw = crop_img.shape[:2]
    side = max(ch, cw)
    square_img = np.zeros((side, side, 3), dtype=np.uint8)
    square_mask = np.zeros((side, side), dtype=np.uint8)
    y_off = (side - ch) // 2
    x_off = (side - cw) // 2
    square_img[y_off : y_off + ch, x_off : x_off + cw] = crop_img
    square_mask[y_off : y_off + ch, x_off : x_off + cw] = crop_mask

    resized_img = cv2.resize(square_img, (target_size, target_size), interpolation=cv2.INTER_AREA)
    resized_mask = cv2.resize(square_mask, (target_size, target_size), interpolation=cv2.INTER_NEAREST)
    _, resized_mask = cv2.threshold(resized_mask, 127, 255, cv2.THRESH_BINARY)

    # Apply clean FOV mask so background stays uniform black
    masked_img = cv2.bitwise_and(resized_img, resized_img, mask=resized_mask)

    erode_px = max(3, int(rim_erosion_px))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * erode_px + 1, 2 * erode_px + 1))
    eroded_mask = cv2.erode(resized_mask, kernel, iterations=1)
    if not np.any(eroded_mask):
        eroded_mask = resized_mask.copy()

    return masked_img, resized_mask, eroded_mask


def preprocess_fundus(
    image_bgr: np.ndarray,
    vision_cfg: VisionConfig,
    quality: QualityAssessment | None = None,
) -> PreprocessedFundus:
    """Run full OpenCV preprocessing: ROI detection, canonical crop, green CLAHE, and illumination norm."""
    roi = quality.roi if quality is not None else detect_retinal_roi(image_bgr, vision_cfg)
    framing_ok = True
    if quality is not None:
        framing_checks = [c for c in quality.checks if c.name == "framing"]
        if framing_checks:
            framing_ok = framing_checks[0].passed

    roi_overlay_bgr = _draw_roi_overlay(image_bgr, roi, framing_ok)

    cropped_bgr, cropped_mask, eroded_mask = _crop_and_canonicalize(
        image_bgr,
        roi,
        target_size=vision_cfg.target_size,
        rim_erosion_px=vision_cfg.rim_erosion_px,
    )

    # Photometric gain normalization inside the FOV mask so global camera exposure
    # shifts (+15% / -15% brightness) cancel out mathematically before feature extraction.
    mask_bool = cropped_mask > 0
    photo_norm = np.zeros_like(cropped_bgr, dtype=np.float32)
    if np.any(mask_bool):
        for ch in range(3):
            vals = cropped_bgr[:, :, ch][mask_bool].astype(np.float32)
            mu = float(vals.mean())
            sd = max(float(vals.std()), 1e-3)
            scaled = (cropped_bgr[:, :, ch].astype(np.float32) - mu) / sd * 42.0 + 128.0
            photo_norm[:, :, ch] = np.where(mask_bool, np.clip(scaled, 0.0, 255.0), 0.0)
    photo_norm_u8 = photo_norm.astype(np.uint8)

    # Green channel + CLAHE on gain-normalized fundus (highest vessel and dark-spot contrast)
    green = photo_norm_u8[:, :, 1]
    tile = max(2, int(vision_cfg.clahe_tile_grid_size))
    clahe = cv2.createCLAHE(clipLimit=vision_cfg.clahe_clip_limit, tileGridSize=(tile, tile))
    green_clahe = clahe.apply(green)
    green_clahe = cv2.bitwise_and(green_clahe, green_clahe, mask=cropped_mask)

    # Resolution-scaled local illumination normalization (zero-DC Gaussian subtraction + LAB CLAHE)
    h, w = photo_norm_u8.shape[:2]
    sigma = max(h, w) * vision_cfg.illumination_sigma_fraction
    background = cv2.GaussianBlur(photo_norm_u8, (0, 0), sigmaX=sigma)
    illum_norm = cv2.addWeighted(photo_norm_u8, 1.0, background, -1.0, 128.0)

    lab = cv2.cvtColor(illum_norm, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    l_ch = clahe.apply(l_ch)
    normalized_bgr = cv2.cvtColor(cv2.merge((l_ch, a_ch, b_ch)), cv2.COLOR_LAB2BGR)
    normalized_bgr = cv2.bitwise_and(normalized_bgr, normalized_bgr, mask=cropped_mask)

    return PreprocessedFundus(
        original_bgr=image_bgr,
        roi_overlay_bgr=roi_overlay_bgr,
        cropped_bgr=cropped_bgr,
        cropped_mask=cropped_mask,
        eroded_mask=eroded_mask,
        green_clahe=green_clahe,
        normalized_bgr=normalized_bgr,
    )


def encode_image_data_uri(
    image: np.ndarray,
    max_dim: int = 512,
    fmt: str = "jpeg",
    quality: int = 88,
) -> str:
    """Encode an OpenCV BGR or grayscale image as a base64 data URI for the local UI."""
    h, w = image.shape[:2]
    if max(h, w) > max_dim:
        scale = max_dim / max(h, w)
        image = cv2.resize(
            image,
            (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )

    if fmt.lower() == "png":
        ok, buf = cv2.imencode(".png", image)
        mime = "image/png"
    else:
        ok, buf = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
        mime = "image/jpeg"

    if not ok:
        raise RuntimeError("Failed to encode OpenCV image for UI transmission.")
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"

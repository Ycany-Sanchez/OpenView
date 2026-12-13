"""OpenCV retinal-region detection and image-quality gating (blur, exposure, framing)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from opensight.config import VisionConfig


@dataclass(frozen=True)
class RetinalROI:
    found: bool
    mask: np.ndarray
    eroded_mask: np.ndarray
    bbox: tuple[int, int, int, int]  # (x, y, w, h)
    circle: tuple[float, float, float]  # (cx, cy, radius)
    area_ratio: float
    circularity: float
    aspect_ratio: float
    center_offset_ratio: float
    border_clipped: bool

    def to_dict(self) -> dict[str, Any]:
        x, y, w, h = self.bbox
        cx, cy, r = self.circle
        return {
            "found": self.found,
            "bbox": {"x": int(x), "y": int(y), "w": int(w), "h": int(h)},
            "circle": {"cx": round(float(cx), 2), "cy": round(float(cy), 2), "radius": round(float(r), 2)},
            "area_ratio": round(float(self.area_ratio), 4),
            "circularity": round(float(self.circularity), 4),
            "aspect_ratio": round(float(self.aspect_ratio), 4),
            "center_offset_ratio": round(float(self.center_offset_ratio), 4),
            "border_clipped": self.border_clipped,
        }


@dataclass(frozen=True)
class CheckResult:
    name: str
    label: str
    passed: bool
    score: float  # 0-100 graded score
    value: float
    unit: str
    threshold_summary: str
    detail: str
    failure_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "label": self.label,
            "passed": self.passed,
            "score": round(float(self.score), 1),
            "value": round(float(self.value), 3),
            "unit": self.unit,
            "threshold_summary": self.threshold_summary,
            "detail": self.detail,
            "failure_reason": self.failure_reason,
        }


@dataclass(frozen=True)
class QualityAssessment:
    passed: bool
    overall_score: float
    roi: RetinalROI
    checks: tuple[CheckResult, ...]
    failure_reasons: tuple[str, ...]
    metrics: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "overall_score": round(float(self.overall_score), 1),
            "roi": self.roi.to_dict(),
            "checks": [c.to_dict() for c in self.checks],
            "failure_reasons": list(self.failure_reasons),
            "metrics": {k: round(float(v), 4) for k, v in self.metrics.items()},
        }


def _lerp_score(value: float, poor: float, good: float) -> float:
    """Linearly interpolate a metric onto [0, 100] between poor and good bounds."""
    if abs(good - poor) < 1e-9:
        return 100.0 if value >= good else 0.0
    frac = (value - poor) / (good - poor)
    return float(np.clip(frac, 0.0, 1.0) * 100.0)


def detect_retinal_roi(image_bgr: np.ndarray, vision_cfg: VisionConfig) -> RetinalROI:
    """Detect the circular retinal field of view (FOV) and an eroded interior mask."""
    h, w = image_bgr.shape[:2]
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    # Combine luminance and red-channel presence to separate retinal disc from dark camera border
    red = image_bgr[:, :, 2]
    combined = np.maximum(gray, red)
    _, raw_mask = cv2.threshold(combined, vision_cfg.fov_min_intensity, 255, cv2.THRESH_BINARY)

    k = max(3, int(vision_cfg.morph_kernel_size) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    cleaned = cv2.morphologyEx(raw_mask, cv2.MORPH_CLOSE, kernel)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel)

    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        empty = np.zeros((h, w), dtype=np.uint8)
        return RetinalROI(
            found=False,
            mask=empty,
            eroded_mask=empty,
            bbox=(0, 0, w, h),
            circle=(w / 2.0, h / 2.0, 0.0),
            area_ratio=0.0,
            circularity=0.0,
            aspect_ratio=0.0,
            center_offset_ratio=1.0,
            border_clipped=True,
        )

    largest = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(largest))
    img_area = float(h * w)
    area_ratio = area / max(img_area, 1.0)

    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.drawContours(mask, [largest], -1, 255, thickness=cv2.FILLED)

    # Erode FOV rim proportionally so camera vignetting at the border is excluded from metrics/features
    erosion_px = max(3, int(round(vision_cfg.rim_erosion_px * (min(h, w) / max(vision_cfg.target_size, 1)))))
    erode_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * erosion_px + 1, 2 * erosion_px + 1))
    eroded = cv2.erode(mask, erode_kernel, iterations=1)
    if not np.any(eroded):
        eroded = mask.copy()

    bx, by, bw, bh = cv2.boundingRect(largest)
    (cx, cy), radius = cv2.minEnclosingCircle(largest)
    perimeter = float(cv2.arcLength(largest, True))
    circularity = (4.0 * math.pi * area) / (perimeter * perimeter) if perimeter > 1e-6 else 0.0
    aspect_ratio = max(bw, bh) / max(min(bw, bh), 1)

    # Center offset normalized by image half-diagonal
    offset_px = math.hypot(cx - (w / 2.0), cy - (h / 2.0))
    center_offset_ratio = offset_px / max(math.hypot(w / 2.0, h / 2.0), 1.0)

    # Detect heavy clipping against image boundaries (more than 12% of contour perimeter touching frame edges)
    pts = largest.reshape(-1, 2)
    touch_margin = 2
    border_pts = (
        (pts[:, 0] <= touch_margin)
        | (pts[:, 0] >= w - 1 - touch_margin)
        | (pts[:, 1] <= touch_margin)
        | (pts[:, 1] >= h - 1 - touch_margin)
    )
    border_clipped = bool(np.mean(border_pts) > 0.14)

    return RetinalROI(
        found=area_ratio > 0.03,
        mask=mask,
        eroded_mask=eroded,
        bbox=(int(bx), int(by), int(bw), int(bh)),
        circle=(float(cx), float(cy), float(radius)),
        area_ratio=area_ratio,
        circularity=float(np.clip(circularity, 0.0, 1.0)),
        aspect_ratio=float(aspect_ratio),
        center_offset_ratio=float(center_offset_ratio),
        border_clipped=border_clipped,
    )


def _check_focus(gray: np.ndarray, roi: RetinalROI, vision_cfg: VisionConfig) -> CheckResult:
    """Resolution-guarded variance of Laplacian strictly inside the eroded retinal FOV."""
    q = vision_cfg.quality
    h, w = gray.shape[:2]
    min_side = min(h, w)
    if min_side < q.min_image_dim:
        res_score = _lerp_score(float(min_side), 32.0, float(q.min_image_dim)) * 0.45
        return CheckResult(
            name="focus",
            label="Focus & Resolution",
            passed=False,
            score=res_score,
            value=float(min_side),
            unit="px min side",
            threshold_summary=f">= {q.min_image_dim}px & var >= {q.min_laplacian_var:.1f}",
            detail=f"Native image size is {w}x{h}px, below minimum {q.min_image_dim}px required for retinal analysis.",
            failure_reason=(
                f"Image resolution is too low ({w}x{h}px; minimum {q.min_image_dim}px per side required)."
            ),
        )

    if not roi.found or not np.any(roi.eroded_mask):
        return CheckResult(
            name="focus",
            label="Focus & Resolution",
            passed=False,
            score=0.0,
            value=0.0,
            unit="Laplacian var",
            threshold_summary=f">= {q.min_laplacian_var:.1f}",
            detail="No retinal field of view detected to measure sharpness.",
            failure_reason="Image is blurry or lacks a detectable retinal region.",
        )

    target_w = vision_cfg.focus_resize_width
    # Only downsample large camera frames; never artificially upscale small inputs
    if w > target_w:
        scale = target_w / max(w, 1)
        resized_size = (target_w, max(1, int(round(h * scale))))
        resized_gray = cv2.resize(gray, resized_size, interpolation=cv2.INTER_AREA)
        resized_mask = cv2.resize(roi.eroded_mask, resized_size, interpolation=cv2.INTER_NEAREST) > 0
        eff_w = target_w
    else:
        resized_gray = gray
        resized_mask = roi.eroded_mask > 0
        eff_w = w

    lap = cv2.Laplacian(resized_gray, cv2.CV_64F)
    lap_var = float(lap[resized_mask].var()) if np.any(resized_mask) else 0.0

    passed = lap_var >= q.min_laplacian_var
    score = _lerp_score(lap_var, q.focus_poor, q.focus_good)
    reason = None if passed else (
        f"Image appears blurry (interior Laplacian variance {lap_var:.1f} < {q.min_laplacian_var:.1f})."
    )
    detail = (
        f"Interior sharpness is {lap_var:.1f} ({w}x{h}px evaluated at {eff_w}px width)."
        if passed
        else f"Interior sharpness ({lap_var:.1f}) fell below minimum threshold ({q.min_laplacian_var:.1f})."
    )

    return CheckResult(
        name="focus",
        label="Focus & Resolution",
        passed=passed,
        score=score,
        value=lap_var,
        unit="Laplacian var",
        threshold_summary=f">= {q.min_laplacian_var:.1f}",
        detail=detail,
        failure_reason=reason,
    )


def _check_exposure(gray: np.ndarray, roi: RetinalROI, vision_cfg: VisionConfig) -> tuple[CheckResult, dict[str, float]]:
    """Evaluate FOV mean brightness, dark pixel fraction, and highlight clipping."""
    q = vision_cfg.quality
    mask_bool = roi.mask > 0
    if not roi.found or not np.any(mask_bool):
        overall_mean = float(gray.mean())
        return (
            CheckResult(
                name="exposure",
                label="Illumination & Exposure",
                passed=False,
                score=0.0,
                value=overall_mean,
                unit="mean intensity",
                threshold_summary=f"{q.min_brightness:.0f} to {q.max_brightness:.0f}",
                detail=f"Mean intensity is {overall_mean:.1f}; no visible retinal region detected.",
                failure_reason="Image is too dark or lacks visible retinal illumination.",
            ),
            {"mean_brightness": overall_mean, "dark_pixel_fraction": 1.0, "bright_pixel_fraction": 0.0},
        )

    fov_pixels = gray[mask_bool]
    mean_b = float(fov_pixels.mean())
    dark_frac = float(np.mean(fov_pixels < 30))
    bright_frac = float(np.mean(fov_pixels > 240))

    reasons: list[str] = []
    if mean_b < q.min_brightness:
        reasons.append(f"Image is too dark (FOV mean brightness {mean_b:.1f} < {q.min_brightness:.0f}).")
    if mean_b > q.max_brightness:
        reasons.append(f"Image is overexposed (FOV mean brightness {mean_b:.1f} > {q.max_brightness:.0f}).")
    if dark_frac > q.max_dark_pixel_fraction:
        reasons.append(
            f"Excessive shadowed retinal area ({dark_frac * 100:.0f}% dark pixels > {q.max_dark_pixel_fraction * 100:.0f}%)."
        )
    if bright_frac > q.max_bright_pixel_fraction:
        reasons.append(
            f"Excessive saturated highlights ({bright_frac * 100:.0f}% clipped pixels > {q.max_bright_pixel_fraction * 100:.0f}%)."
        )

    if mean_b < q.exposure_good_low:
        base_score = _lerp_score(mean_b, q.min_brightness * 0.65, q.exposure_good_low)
    elif mean_b > q.exposure_good_high:
        base_score = _lerp_score(mean_b, q.max_brightness * 1.08, q.exposure_good_high)
    else:
        base_score = 100.0

    # Penalize severe dark/saturated clipping
    clip_penalty = 0.0
    if dark_frac > q.max_dark_pixel_fraction:
        clip_penalty += 40.0
    if bright_frac > q.max_bright_pixel_fraction:
        clip_penalty += 40.0
    score = float(np.clip(base_score - clip_penalty, 0.0, 100.0))

    passed = len(reasons) == 0
    detail = (
        f"FOV mean intensity {mean_b:.1f} (dark {dark_frac * 100:.1f}%, clipped {bright_frac * 100:.1f}%)."
    )
    return (
        CheckResult(
            name="exposure",
            label="Illumination & Exposure",
            passed=passed,
            score=score,
            value=mean_b,
            unit="mean intensity",
            threshold_summary=f"{q.min_brightness:.0f} to {q.max_brightness:.0f}",
            detail=detail,
            failure_reason=" ".join(reasons) if reasons else None,
        ),
        {
            "mean_brightness": mean_b,
            "dark_pixel_fraction": dark_frac,
            "bright_pixel_fraction": bright_frac,
        },
    )


def _check_framing(roi: RetinalROI, vision_cfg: VisionConfig) -> CheckResult:
    """Validate retinal FOV coverage, circularity, aspect ratio, and centering."""
    q = vision_cfg.quality
    if not roi.found:
        return CheckResult(
            name="framing",
            label="Retinal Framing & Coverage",
            passed=False,
            score=0.0,
            value=0.0,
            unit="FOV coverage",
            threshold_summary=f"{q.min_fov_area_ratio * 100:.0f}%-{q.max_fov_area_ratio * 100:.0f}% area",
            detail="No retinal field of view could be isolated from the frame.",
            failure_reason="Poorly framed image: retinal region could not be detected.",
        )

    reasons: list[str] = []
    if roi.area_ratio < q.min_fov_area_ratio:
        reasons.append(
            f"Retinal FOV is too small ({roi.area_ratio * 100:.1f}% < {q.min_fov_area_ratio * 100:.0f}% of frame)."
        )
    if roi.area_ratio > q.max_fov_area_ratio:
        reasons.append(
            f"Retinal FOV fills almost the entire frame without a detectable circular aperture ({roi.area_ratio * 100:.1f}%)."
        )
    if roi.aspect_ratio > q.max_aspect_ratio:
        reasons.append(
            f"Retinal region is distorted or clipped (aspect ratio {roi.aspect_ratio:.2f} > {q.max_aspect_ratio:.2f})."
        )
    if roi.circularity < q.min_circularity:
        reasons.append(
            f"Retinal boundary is irregular or partially cut off (circularity {roi.circularity:.2f} < {q.min_circularity:.2f})."
        )
    if roi.center_offset_ratio > q.max_center_offset_ratio:
        reasons.append(
            f"Retinal field of view is poorly centered (offset {roi.center_offset_ratio * 100:.1f}% > {q.max_center_offset_ratio * 100:.0f}%)."
        )
    if roi.border_clipped:
        reasons.append("Retinal field of view is clipped against the image border.")

    # Graded framing score combining coverage, circularity, and centering
    cov_score = 100.0 if q.min_fov_area_ratio <= roi.area_ratio <= q.max_fov_area_ratio else _lerp_score(
        roi.area_ratio, 0.05, q.min_fov_area_ratio
    )
    circ_score = _lerp_score(roi.circularity, 0.35, 0.85)
    center_score = _lerp_score(roi.center_offset_ratio, 0.42, 0.06)
    score = 0.40 * cov_score + 0.35 * circ_score + 0.25 * center_score
    if roi.border_clipped:
        score = min(score, 45.0)

    passed = len(reasons) == 0
    detail = (
        f"FOV area {roi.area_ratio * 100:.1f}%, circularity {roi.circularity:.2f}, "
        f"center offset {roi.center_offset_ratio * 100:.1f}%."
    )
    return CheckResult(
        name="framing",
        label="Retinal Framing & Coverage",
        passed=passed,
        score=float(np.clip(score, 0.0, 100.0)),
        value=roi.area_ratio * 100.0,
        unit="% FOV",
        threshold_summary=f"{q.min_fov_area_ratio * 100:.0f}%-{q.max_fov_area_ratio * 100:.0f}% area, circ >= {q.min_circularity:.2f}",
        detail=detail,
        failure_reason=" ".join(reasons) if reasons else None,
    )


def assess_quality(image_bgr: np.ndarray, vision_cfg: VisionConfig) -> QualityAssessment:
    """Run retinal-region detection and all OpenCV image-quality checks."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    roi = detect_retinal_roi(image_bgr, vision_cfg)

    focus_check = _check_focus(gray, roi, vision_cfg)
    exposure_check, exp_metrics = _check_exposure(gray, roi, vision_cfg)
    framing_check = _check_framing(roi, vision_cfg)

    checks = (focus_check, exposure_check, framing_check)
    failure_reasons = tuple(c.failure_reason for c in checks if c.failure_reason)
    passed = all(c.passed for c in checks)
    mean_score = float(np.mean([c.score for c in checks]))
    if passed:
        overall_score = mean_score
    else:
        failed_min = min(c.score for c in checks if not c.passed)
        overall_score = min(mean_score, failed_min, 59.0)

    metrics = {
        "laplacian_variance": focus_check.value,
        "mean_brightness": exp_metrics["mean_brightness"],
        "dark_pixel_fraction": exp_metrics["dark_pixel_fraction"],
        "bright_pixel_fraction": exp_metrics["bright_pixel_fraction"],
        "fov_area_ratio": roi.area_ratio,
        "fov_circularity": roi.circularity,
        "fov_aspect_ratio": roi.aspect_ratio,
        "fov_center_offset_ratio": roi.center_offset_ratio,
    }

    return QualityAssessment(
        passed=passed,
        overall_score=overall_score,
        roi=roi,
        checks=checks,
        failure_reasons=failure_reasons,
        metrics=metrics,
    )

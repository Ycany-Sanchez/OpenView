"""Interpretable classical OpenCV feature extraction inside the rim-eroded retinal FOV.

NOTE: Candidate dark and bright regions extracted here are computer-vision
candidate blobs only — they are NOT validated or confirmed clinical lesions.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.stats import skew

from opensight.config import VisionConfig
from opensight.vision.preprocess import PreprocessedFundus

FEATURE_DESCRIPTIONS: dict[str, str] = {
    "rgb_r_mean": "Red channel mean intensity inside retinal interior",
    "rgb_g_mean": "Green channel mean intensity inside retinal interior",
    "rgb_b_mean": "Blue channel mean intensity inside retinal interior",
    "rgb_r_std": "Red channel intensity dispersion",
    "rgb_g_std": "Green channel intensity dispersion",
    "rgb_b_std": "Blue channel intensity dispersion",
    "rg_ratio": "Red-to-green mean reflectance ratio",
    "gb_ratio": "Green-to-blue mean reflectance ratio",
    "lab_l_mean": "LAB lightness mean inside retinal interior",
    "lab_l_std": "LAB lightness dispersion",
    "lab_a_mean": "LAB red-green chromatic axis mean",
    "lab_a_std": "LAB red-green chromatic dispersion",
    "lab_b_mean": "LAB yellow-blue chromatic axis mean",
    "lab_b_std": "LAB yellow-blue chromatic dispersion",
    "green_clahe_mean": "CLAHE green-channel mean intensity",
    "green_clahe_std": "CLAHE green-channel contrast dispersion",
    "green_clahe_iqr": "CLAHE green-channel interquartile range",
    "green_clahe_skew": "CLAHE green-channel distribution skewness",
    "sobel_grad_mean": "Mean Sobel edge gradient inside retinal interior",
    "sobel_grad_p95": "95th percentile Sobel gradient energy",
    "laplacian_interior_var": "Interior Laplacian texture variance",
    "glcm_contrast": "GLCM local contrast on quantized green CLAHE",
    "glcm_dissimilarity": "GLCM dissimilarity on quantized green CLAHE",
    "glcm_homogeneity": "GLCM homogeneity on quantized green CLAHE",
    "glcm_energy": "GLCM angular second moment / energy",
    "glcm_entropy": "GLCM texture entropy",
    "dark_cand_count": "Candidate compact dark-spot count (shade-corrected green)",
    "dark_cand_small_count": "Candidate small dark-dot count (micro-spot scale)",
    "dark_cand_large_count": "Candidate larger dark-blot count",
    "dark_cand_area_ratio": "Candidate dark-spot area fraction of retinal interior",
    "dark_cand_mean_contrast": "Mean shade-corrected contrast of candidate dark spots",
    "dark_cand_quadrants_active": "Retinal quadrants containing candidate dark spots (0-4)",
    "bright_cand_count": "Candidate bright-patch count (optic-disc suppressed)",
    "bright_cand_area_ratio": "Candidate bright-patch area fraction of retinal interior",
    "bright_cand_mean_contrast": "Mean shade-corrected contrast of candidate bright patches",
    "bright_cand_quadrants_active": "Retinal quadrants containing candidate bright patches (0-4)",
    "vessel_blackhat_mean": "Multi-scale morphological black-hat vessel/dark-structure response",
    "vessel_blackhat_p95": "95th percentile morphological black-hat response",
}


@dataclass(frozen=True)
class FeatureExtractionResult:
    features: dict[str, float]
    dark_candidate_mask: np.ndarray
    bright_candidate_mask: np.ndarray
    candidate_overlay_bgr: np.ndarray


def _compute_glcm_features(green_clahe: np.ndarray, mask_bool: np.ndarray, levels: int = 8) -> dict[str, float]:
    """Fast pure-NumPy 8-level symmetric GLCM averaged over horizontal (0 deg) and vertical (90 deg)."""
    q = np.clip((green_clahe.astype(np.int32) * levels) // 256, 0, levels - 1)
    glcm = np.zeros((levels, levels), dtype=np.float64)

    # Horizontal pairs inside mask
    valid_h = mask_bool[:, :-1] & mask_bool[:, 1:]
    if np.any(valid_h):
        a = q[:, :-1][valid_h]
        b = q[:, 1:][valid_h]
        np.add.at(glcm, (a, b), 1.0)
        np.add.at(glcm, (b, a), 1.0)

    # Vertical pairs inside mask
    valid_v = mask_bool[:-1, :] & mask_bool[1:, :]
    if np.any(valid_v):
        a = q[:-1, :][valid_v]
        b = q[1:, :][valid_v]
        np.add.at(glcm, (a, b), 1.0)
        np.add.at(glcm, (b, a), 1.0)

    total = glcm.sum()
    if total <= 0:
        return {
            "glcm_contrast": 0.0,
            "glcm_dissimilarity": 0.0,
            "glcm_homogeneity": 1.0,
            "glcm_energy": 1.0,
            "glcm_entropy": 0.0,
        }

    p = glcm / total
    ii, jj = np.indices((levels, levels))
    diff = np.abs(ii - jj)

    contrast = float(np.sum(p * (diff ** 2)))
    dissimilarity = float(np.sum(p * diff))
    homogeneity = float(np.sum(p / (1.0 + diff)))
    energy = float(np.sqrt(np.sum(p * p)))
    nz = p[p > 0]
    entropy = float(-np.sum(nz * np.log2(nz)))

    return {
        "glcm_contrast": contrast,
        "glcm_dissimilarity": dissimilarity,
        "glcm_homogeneity": homogeneity,
        "glcm_energy": energy,
        "glcm_entropy": entropy,
    }


def _detect_optic_disc_mask(cropped_bgr: np.ndarray, eroded_mask: np.ndarray) -> np.ndarray:
    """Approximate the smooth bright optic disc while penalizing sharp bright exudate clusters."""
    gray = cv2.cvtColor(cropped_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    mask_bool = eroded_mask > 0
    if not np.any(mask_bool):
        return np.zeros_like(eroded_mask)

    smooth_lum = cv2.GaussianBlur(gray, (35, 35), sigmaX=12.0)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    local_edge = cv2.GaussianBlur(cv2.magnitude(gx, gy), (25, 25), sigmaX=8.0)

    # Prefer large smooth bright discs over high-gradient exudate clusters
    disc_score = smooth_lum / (1.0 + 0.04 * local_edge)
    disc_score[~mask_bool] = -1.0
    _, _, _, max_loc = cv2.minMaxLoc(disc_score)
    h, w = eroded_mask.shape[:2]
    disc_r = int(round(min(h, w) * 0.115))
    disc_mask = np.zeros_like(eroded_mask)
    cv2.circle(disc_mask, max_loc, disc_r, 255, thickness=-1)
    return disc_mask


def _count_active_quadrants(centroids: list[tuple[float, float]], h: int, w: int) -> int:
    quads: set[tuple[int, int]] = set()
    mid_x, mid_y = w / 2.0, h / 2.0
    for cx, cy in centroids:
        quads.add((1 if cx >= mid_x else 0, 1 if cy >= mid_y else 0))
    return len(quads)


def _extract_candidate_regions(
    prep: PreprocessedFundus,
    vision_cfg: VisionConfig,
) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
    """Detect shade-corrected candidate compact dark and bright regions inside the eroded FOV."""
    fcfg = vision_cfg.features
    h, w = prep.cropped_bgr.shape[:2]
    eroded_bool = prep.eroded_mask > 0
    retinal_area = float(np.sum(eroded_bool))
    if retinal_area < 10.0:
        empty = np.zeros((h, w), dtype=np.uint8)
        return (
            {
                "dark_cand_count": 0.0,
                "dark_cand_small_count": 0.0,
                "dark_cand_large_count": 0.0,
                "dark_cand_area_ratio": 0.0,
                "dark_cand_mean_contrast": 0.0,
                "dark_cand_quadrants_active": 0.0,
                "bright_cand_count": 0.0,
                "bright_cand_area_ratio": 0.0,
                "bright_cand_mean_contrast": 0.0,
                "bright_cand_quadrants_active": 0.0,
            },
            empty,
            empty,
        )

    # Use illumination-normalized green channel so global brightness drift does not skew candidates
    norm_green_u8 = prep.normalized_bgr[:, :, 1]
    green = norm_green_u8.astype(np.float32)
    k = max(15, int(fcfg.shade_median_kernel) | 1)
    bg = cv2.medianBlur(norm_green_u8, k).astype(np.float32)

    # Darkness response: positive where pixels are darker than local retinal background
    darkness = bg - green
    dark_vals = darkness[eroded_bool]
    d_med = float(np.median(dark_vals))
    d_mad = float(np.median(np.abs(dark_vals - d_med)))
    d_sigma = max(1.4826 * d_mad, 2.0)
    dark_thresh = d_med + fcfg.dark_k_sigma * d_sigma

    raw_dark = ((darkness > dark_thresh) & eroded_bool).astype(np.uint8) * 255
    n_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(raw_dark, connectivity=8)

    dark_filtered = np.zeros((h, w), dtype=np.uint8)
    dark_areas: list[float] = []
    dark_small = 0
    dark_large = 0
    dark_contrasts: list[float] = []
    dark_centroids: list[tuple[float, float]] = []

    for lbl in range(1, n_labels):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area < fcfg.min_candidate_area or area > fcfg.max_candidate_area:
            continue

        comp = (labels == lbl).astype(np.uint8) * 255
        contours, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        cnt = contours[0]

        # Reject thin elongated vessel fragments using rotated bounding box elongation + solidity
        if area >= 10:
            (_, _), (rw, rh), _ = cv2.minAreaRect(cnt)
            elongation = max(rw, rh) / max(min(rw, rh), 1.0)
            hull = cv2.convexHull(cnt)
            hull_area = float(cv2.contourArea(hull))
            solidity = area / max(hull_area, 1.0)
            if elongation > fcfg.max_dark_elongation or solidity < fcfg.min_dark_solidity:
                continue

        dark_filtered[labels == lbl] = 255
        dark_areas.append(float(area))
        if area <= fcfg.small_candidate_max_area:
            dark_small += 1
        else:
            dark_large += 1
        dark_contrasts.append(float(darkness[labels == lbl].mean()))
        dark_centroids.append((float(centroids[lbl][0]), float(centroids[lbl][1])))

    # Brightness response: positive where pixels are brighter than local retinal background
    # Suppress optic-disc region so healthy optic disc isn't counted as bright exudates
    optic_disc_mask = _detect_optic_disc_mask(prep.cropped_bgr, prep.eroded_mask)
    bright_valid = eroded_bool & (optic_disc_mask == 0)

    brightness = green - bg
    b_vals = brightness[bright_valid] if np.any(bright_valid) else brightness[eroded_bool]
    b_med = float(np.median(b_vals))
    b_mad = float(np.median(np.abs(b_vals - b_med)))
    b_sigma = max(1.4826 * b_mad, 2.2)
    bright_thresh = b_med + fcfg.bright_k_sigma * b_sigma

    raw_bright = ((brightness > bright_thresh) & bright_valid).astype(np.uint8) * 255
    nb_labels, b_labels, b_stats, b_centroids = cv2.connectedComponentsWithStats(raw_bright, connectivity=8)

    bright_filtered = np.zeros((h, w), dtype=np.uint8)
    bright_areas: list[float] = []
    bright_contrasts: list[float] = []
    bright_centroids: list[tuple[float, float]] = []

    for lbl in range(1, nb_labels):
        area = int(b_stats[lbl, cv2.CC_STAT_AREA])
        if area < fcfg.min_candidate_area or area > fcfg.max_candidate_area:
            continue
        bright_filtered[b_labels == lbl] = 255
        bright_areas.append(float(area))
        bright_contrasts.append(float(brightness[b_labels == lbl].mean()))
        bright_centroids.append((float(b_centroids[lbl][0]), float(b_centroids[lbl][1])))

    feats = {
        "dark_cand_count": float(len(dark_areas)),
        "dark_cand_small_count": float(dark_small),
        "dark_cand_large_count": float(dark_large),
        "dark_cand_area_ratio": float(sum(dark_areas) / retinal_area),
        "dark_cand_mean_contrast": float(np.mean(dark_contrasts)) if dark_contrasts else 0.0,
        "dark_cand_quadrants_active": float(_count_active_quadrants(dark_centroids, h, w)),
        "bright_cand_count": float(len(bright_areas)),
        "bright_cand_area_ratio": float(sum(bright_areas) / retinal_area),
        "bright_cand_mean_contrast": float(np.mean(bright_contrasts)) if bright_contrasts else 0.0,
        "bright_cand_quadrants_active": float(_count_active_quadrants(bright_centroids, h, w)),
    }
    return feats, dark_filtered, bright_filtered


def _render_candidate_overlay(
    cropped_bgr: np.ndarray,
    dark_mask: np.ndarray,
    bright_mask: np.ndarray,
) -> np.ndarray:
    """Draw non-diagnostic optical markers around candidate dark (cyan) and bright (gold) regions."""
    overlay = cropped_bgr.copy()

    # Candidate dark spots -> cool cyan outline rings
    dark_contours, _ = cv2.findContours(dark_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in dark_contours:
        (cx, cy), radius = cv2.minEnclosingCircle(cnt)
        r = max(4, int(round(radius)) + 2)
        cv2.circle(overlay, (int(round(cx)), int(round(cy))), r, (242, 206, 108), 1, lineType=cv2.LINE_AA)

    # Candidate bright spots -> crisp amber-gold outline rings
    bright_contours, _ = cv2.findContours(bright_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in bright_contours:
        (cx, cy), radius = cv2.minEnclosingCircle(cnt)
        r = max(4, int(round(radius)) + 2)
        cv2.circle(overlay, (int(round(cx)), int(round(cy))), r, (92, 198, 252), 1, lineType=cv2.LINE_AA)

    return overlay


def extract_fundus_features(
    prep: PreprocessedFundus,
    vision_cfg: VisionConfig,
) -> FeatureExtractionResult:
    """Extract the full classical OpenCV feature vector inside the rim-eroded retinal FOV."""
    mask_bool = prep.eroded_mask > 0
    features: dict[str, float] = {}

    if not np.any(mask_bool):
        for key in FEATURE_DESCRIPTIONS:
            features[key] = 0.0
        empty = np.zeros(prep.cropped_bgr.shape[:2], dtype=np.uint8)
        return FeatureExtractionResult(
            features=features,
            dark_candidate_mask=empty,
            bright_candidate_mask=empty,
            candidate_overlay_bgr=prep.cropped_bgr.copy(),
        )

    # 1. Color distribution (RGB + LAB) inside eroded FOV from illumination-normalized image
    #    Using normalized_bgr prevents global camera exposure/gain shifts from destabilizing features.
    rgb = cv2.cvtColor(prep.normalized_bgr, cv2.COLOR_BGR2RGB)
    rgb_pix = rgb[mask_bool].astype(np.float64)
    r_mean, g_mean, b_mean = rgb_pix.mean(axis=0)
    r_std, g_std, b_std = rgb_pix.std(axis=0)

    lab = cv2.cvtColor(prep.normalized_bgr, cv2.COLOR_BGR2LAB)
    lab_pix = lab[mask_bool].astype(np.float64)
    l_mean, a_mean, lb_mean = lab_pix.mean(axis=0)
    l_std, a_std, lb_std = lab_pix.std(axis=0)

    features.update(
        {
            "rgb_r_mean": float(r_mean),
            "rgb_g_mean": float(g_mean),
            "rgb_b_mean": float(b_mean),
            "rgb_r_std": float(r_std),
            "rgb_g_std": float(g_std),
            "rgb_b_std": float(b_std),
            "rg_ratio": float(r_mean / max(g_mean, 1.0)),
            "gb_ratio": float(g_mean / max(b_mean, 1.0)),
            "lab_l_mean": float(l_mean),
            "lab_l_std": float(l_std),
            "lab_a_mean": float(a_mean),
            "lab_a_std": float(a_std),
            "lab_b_mean": float(lb_mean),
            "lab_b_std": float(lb_std),
        }
    )

    # 2. Green-CLAHE distribution & edge gradient energy
    gc_pix = prep.green_clahe[mask_bool].astype(np.float64)
    q25, q75 = np.percentile(gc_pix, [25, 75])
    gc_skew = float(skew(gc_pix)) if gc_pix.size > 10 and np.std(gc_pix) > 1e-6 else 0.0

    gx = cv2.Sobel(prep.green_clahe, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(prep.green_clahe, cv2.CV_64F, 0, 1, ksize=3)
    grad_mag = np.hypot(gx, gy)[mask_bool]
    lap_var = float(cv2.Laplacian(prep.green_clahe, cv2.CV_64F)[mask_bool].var())

    features.update(
        {
            "green_clahe_mean": float(gc_pix.mean()),
            "green_clahe_std": float(gc_pix.std()),
            "green_clahe_iqr": float(q75 - q25),
            "green_clahe_skew": gc_skew,
            "sobel_grad_mean": float(grad_mag.mean()),
            "sobel_grad_p95": float(np.percentile(grad_mag, 95)),
            "laplacian_interior_var": lap_var,
        }
    )

    # 3. GLCM texture on quantized green CLAHE
    features.update(_compute_glcm_features(prep.green_clahe, mask_bool))

    # 4. Candidate dark & bright morphological features
    cand_feats, dark_mask, bright_mask = _extract_candidate_regions(prep, vision_cfg)
    features.update(cand_feats)

    # 5. True multi-scale morphological black-hat vessel / dark-structure energy (7, 15, 25 px)
    bh_responses = [
        cv2.morphologyEx(
            prep.green_clahe,
            cv2.MORPH_BLACKHAT,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ks, ks)),
        )
        for ks in (7, 15, 25)
    ]
    blackhat = np.maximum.reduce(bh_responses)
    bh_vals = blackhat[mask_bool].astype(np.float64)
    features.update(
        {
            "vessel_blackhat_mean": float(bh_vals.mean()),
            "vessel_blackhat_p95": float(np.percentile(bh_vals, 95)),
        }
    )

    # Guarantee deterministic ordering matching FEATURE_DESCRIPTIONS
    ordered_features = {k: float(features[k]) for k in FEATURE_DESCRIPTIONS}
    overlay = _render_candidate_overlay(prep.cropped_bgr, dark_mask, bright_mask)

    return FeatureExtractionResult(
        features=ordered_features,
        dark_candidate_mask=dark_mask,
        bright_candidate_mask=bright_mask,
        candidate_overlay_bgr=overlay,
    )

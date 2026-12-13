"""Tests for OpenCV image I/O, retinal FOV detection, quality gates, preprocessing, and features."""

from __future__ import annotations

from dataclasses import replace
import math
from pathlib import Path

import cv2
import numpy as np
import pytest

from opensight.config import load_config
from opensight.data.synthetic import _render_synthetic_fundus
from opensight.exceptions import MissingDataError, UnreadableImageError, UnsupportedFileError
from opensight.vision import (
    FEATURE_DESCRIPTIONS,
    assess_quality,
    extract_fundus_features,
    load_image,
    preprocess_fundus,
)


def test_load_image_error_handling(tmp_path: Path) -> None:
    with pytest.raises(MissingDataError):
        load_image(tmp_path / "missing.png")

    bad_ext = tmp_path / "notes.txt"
    bad_ext.write_text("not an image", encoding="utf-8")
    with pytest.raises(UnsupportedFileError):
        load_image(bad_ext)

    corrupt = tmp_path / "corrupt.png"
    corrupt.write_bytes(b"definitely-not-a-valid-png-stream")
    with pytest.raises(UnreadableImageError):
        load_image(corrupt)


def test_quality_gate_passes_clean_and_flags_degradations() -> None:
    cfg = load_config()
    rng = np.random.default_rng(123)

    clean = _render_synthetic_fundus(512, grade=2, eye_side="OD", rng=rng, degradation="none")
    qa_clean = assess_quality(clean, cfg.vision)
    assert qa_clean.passed is True
    assert qa_clean.roi.found is True
    assert qa_clean.failure_reasons == ()

    blurry = _render_synthetic_fundus(512, grade=2, eye_side="OD", rng=rng, degradation="blurry")
    qa_blur = assess_quality(blurry, cfg.vision)
    assert qa_blur.passed is False
    assert any("blurry" in r.lower() for r in qa_blur.failure_reasons)

    dark = _render_synthetic_fundus(512, grade=2, eye_side="OD", rng=rng, degradation="too_dark")
    qa_dark = assess_quality(dark, cfg.vision)
    assert qa_dark.passed is False
    assert any("dark" in r.lower() for r in qa_dark.failure_reasons)

    over = _render_synthetic_fundus(512, grade=2, eye_side="OD", rng=rng, degradation="overexposed")
    qa_over = assess_quality(over, cfg.vision)
    assert qa_over.passed is False
    assert any("overexposed" in r.lower() or "saturated" in r.lower() for r in qa_over.failure_reasons)

    framed = _render_synthetic_fundus(512, grade=2, eye_side="OD", rng=rng, degradation="poorly_framed")
    qa_framed = assess_quality(framed, cfg.vision)
    assert qa_framed.passed is False
    assert qa_framed.overall_score <= 59.0
    framing_check = next(c for c in qa_framed.checks if c.name == "framing")
    assert framing_check.passed is False

    # Low-resolution thumbnails (e.g. 64x64) must never bypass quality gating via upscaling
    tiny = cv2.resize(clean, (64, 64), interpolation=cv2.INTER_AREA)
    qa_tiny = assess_quality(tiny, cfg.vision)
    assert qa_tiny.passed is False
    assert qa_tiny.overall_score <= 59.0
    assert any("resolution" in r.lower() for r in qa_tiny.failure_reasons)


def test_preprocessing_and_feature_extraction() -> None:
    cfg = load_config()
    rng = np.random.default_rng(99)

    img_g0 = _render_synthetic_fundus(512, grade=0, eye_side="OS", rng=rng, degradation="none")
    img_g4 = _render_synthetic_fundus(512, grade=4, eye_side="OD", rng=rng, degradation="none")

    prep_0 = preprocess_fundus(img_g0, cfg.vision)
    prep_4 = preprocess_fundus(img_g4, cfg.vision)

    assert prep_0.cropped_bgr.shape == (cfg.vision.target_size, cfg.vision.target_size, 3)
    assert prep_0.green_clahe.shape == (cfg.vision.target_size, cfg.vision.target_size)
    assert prep_0.normalized_bgr.shape == (cfg.vision.target_size, cfg.vision.target_size, 3)

    feat_0 = extract_fundus_features(prep_0, cfg.vision)
    feat_4 = extract_fundus_features(prep_4, cfg.vision)

    assert set(feat_0.features.keys()) == set(FEATURE_DESCRIPTIONS.keys())
    assert all(math.isfinite(v) for v in feat_0.features.values())
    assert feat_4.features["dark_cand_count"] > feat_0.features["dark_cand_count"]
    assert feat_4.features["bright_cand_count"] > feat_0.features["bright_cand_count"]

    # Confirm normalized_bgr is actively consumed by feature extraction
    perturbed_norm = np.clip(prep_0.normalized_bgr.astype(np.int16) + 25, 0, 255).astype(np.uint8)
    feat_perturbed = extract_fundus_features(replace(prep_0, normalized_bgr=perturbed_norm), cfg.vision)
    assert feat_perturbed.features["rgb_g_mean"] != feat_0.features["rgb_g_mean"]

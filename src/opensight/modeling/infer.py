"""Inference with OpenCV quality gating and model-uncertainty deferral ("unable to assess")."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from opensight.config import AppConfig
from opensight.data.loader import SampleRecord
from opensight.exceptions import ModelNotTrainedError
from opensight.vision import (
    FEATURE_DESCRIPTIONS,
    assess_quality,
    encode_image_data_uri,
    extract_fundus_features,
    load_image,
    preprocess_fundus,
)


@dataclass(frozen=True)
class LoadedModel:
    estimator: Any
    metadata: dict[str, Any]
    feature_names: tuple[str, ...]
    feature_means: dict[str, float]
    feature_stds: dict[str, float]
    feature_importances: dict[str, float]


def load_trained_model(config: AppConfig) -> LoadedModel:
    """Load persisted scikit-learn pipeline and metadata from artifacts."""
    if not config.artifacts.model_path.is_file() or not config.artifacts.metadata_path.is_file():
        raise ModelNotTrainedError(
            f"Trained model artifacts not found in '{config.artifacts.output_dir}'. "
            "Run `opensight train` (or `opensight pipeline`) before running inference or evaluation."
        )

    estimator = joblib.load(config.artifacts.model_path)
    metadata = json.loads(config.artifacts.metadata_path.read_text(encoding="utf-8"))
    feature_names = tuple(metadata["feature_names"])
    return LoadedModel(
        estimator=estimator,
        metadata=metadata,
        feature_names=feature_names,
        feature_means=metadata.get("feature_means", {}),
        feature_stds=metadata.get("feature_stds", {}),
        feature_importances=metadata.get("feature_importances", {}),
    )


def _compute_feature_highlights(
    features: dict[str, float],
    loaded_model: LoadedModel,
    top_k: int = 6,
) -> list[dict[str, Any]]:
    """Rank interpretable OpenCV features by combined model importance and sample deviation."""
    highlights: list[dict[str, Any]] = []
    for name in loaded_model.feature_names:
        val = float(features[name])
        mean = float(loaded_model.feature_means.get(name, 0.0))
        std = max(float(loaded_model.feature_stds.get(name, 1.0)), 1e-6)
        imp = float(loaded_model.feature_importances.get(name, 0.0))
        z_score = (val - mean) / std
        salience = imp * (0.35 + min(abs(z_score), 4.0))
        highlights.append(
            {
                "name": name,
                "description": FEATURE_DESCRIPTIONS.get(name, name),
                "value": round(val, 4),
                "train_mean": round(mean, 4),
                "z_score": round(z_score, 2),
                "importance": round(imp, 4),
                "salience": salience,
            }
        )

    highlights.sort(key=lambda item: item["salience"], reverse=True)
    for item in highlights:
        item.pop("salience", None)
    return highlights[:top_k]


def analyze_image_path(
    image_path: str | Path,
    config: AppConfig,
    loaded_model: LoadedModel,
    record: SampleRecord | None = None,
    include_stage_images: bool = True,
) -> dict[str, Any]:
    """Run full OpenCV inspection, quality gate, preprocessing, and research inference."""
    image_bgr = load_image(image_path, config.dataset.supported_extensions)
    quality = assess_quality(image_bgr, config.vision)
    prep = preprocess_fundus(image_bgr, config.vision, quality)
    feat_res = extract_fundus_features(prep, config.vision)

    u_low = config.modeling.uncertainty_low
    u_high = config.modeling.uncertainty_high
    threshold = config.modeling.decision_threshold

    if not quality.passed:
        status = "unable_to_assess"
        deferral_reason = "quality_gate_failed"
        outcome_label = "Unable to Assess"
        research_score: float | None = None
        predicted_binary: int | None = None
        research_signal = "unable_to_assess"
        explanation = (
            "Image failed OpenCV quality validation and was flagged unsuitable for analysis: "
            + " ".join(quality.failure_reasons)
        )
        feature_highlights: list[dict[str, Any]] = []
    else:
        vec = np.asarray(
            [[feat_res.features[name] for name in loaded_model.feature_names]],
            dtype=np.float64,
        )
        prob = float(loaded_model.estimator.predict_proba(vec)[0, 1])
        research_score = round(prob, 4)
        feature_highlights = _compute_feature_highlights(feat_res.features, loaded_model)

        if u_low <= prob <= u_high:
            status = "unable_to_assess"
            deferral_reason = "model_uncertainty_band"
            outcome_label = "Unable to Assess"
            predicted_binary = None
            research_signal = "uncertain"
            explanation = (
                f"Model research score ({prob:.2f}) falls within the configured uncertainty band "
                f"({u_low:.2f} to {u_high:.2f}). OpenSight defers uncertain outputs rather than forcing a label."
            )
        else:
            status = "assessed"
            deferral_reason = None
            predicted_binary = 1 if prob >= threshold else 0
            if predicted_binary == 1:
                research_signal = "higher_research_signal"
                outcome_label = f"Higher Research Score ({config.dataset.target_label_display})"
                explanation = (
                    f"Model research score ({prob:.2f}) meets or exceeds the decision threshold ({threshold:.2f}) "
                    f"and lies outside the uncertainty band ({u_low:.2f} to {u_high:.2f}) "
                    f"for the single dataset label '{config.dataset.target_label_name}'. "
                    "This is an unvalidated research output, not a clinical diagnosis."
                )
            else:
                research_signal = "lower_research_signal"
                outcome_label = f"Lower Research Score ({config.dataset.negative_label_display})"
                explanation = (
                    f"Model research score ({prob:.2f}) is below the decision threshold ({threshold:.2f}) "
                    f"and lies outside the uncertainty band ({u_low:.2f} to {u_high:.2f}) "
                    f"for the single dataset label '{config.dataset.target_label_name}'. "
                    "A low research score never rules out eye disease."
                )

    stages: list[dict[str, str]] = []
    if include_stage_images:
        stages = [
            {
                "key": "original",
                "title": "Original Fundus",
                "caption": "Raw image decoded from the configured dataset without modification.",
                "image_uri": encode_image_data_uri(prep.original_bgr),
            },
            {
                "key": "roi_overlay",
                "title": "Retinal FOV Detection",
                "caption": "OpenCV circular aperture contour, enclosing disc, and framing bounding box.",
                "image_uri": encode_image_data_uri(prep.roi_overlay_bgr),
            },
            {
                "key": "cropped",
                "title": "Canonical Crop",
                "caption": f"Retinal field of view tightly cropped and normalized to {config.vision.target_size}x{config.vision.target_size}px.",
                "image_uri": encode_image_data_uri(prep.cropped_bgr),
            },
            {
                "key": "green_clahe",
                "title": "Green Channel + CLAHE",
                "caption": "Contrast-limited adaptive equalization on the green channel to accentuate vessels and dark spots.",
                "image_uri": encode_image_data_uri(prep.green_clahe),
            },
            {
                "key": "normalized",
                "title": "Illumination Normalized",
                "caption": "Resolution-scaled Gaussian background subtraction with LAB lightness equalization.",
                "image_uri": encode_image_data_uri(prep.normalized_bgr),
            },
            {
                "key": "candidate_overlay",
                "title": "Candidate Regions (CV)",
                "caption": "Unvalidated computer-vision candidate dark spots (cyan) and bright patches (gold) inside the rim-eroded FOV.",
                "image_uri": encode_image_data_uri(feat_res.candidate_overlay_bgr),
            },
        ]

    sample_meta: dict[str, Any] | None = None
    if record is not None:
        sample_meta = {
            "image_id": record.image_id,
            "split": record.split,
            "raw_grade": record.raw_grade,
            "binary_label": record.binary_label,
            "label_name": record.label_name,
            "patient_id": record.patient_id,
            "eye_side": record.eye_side,
            "is_synthetic": record.is_synthetic,
            "synthetic_degradation": record.synthetic_degradation,
        }

    return {
        "sample": sample_meta,
        "dataset_is_synthetic": config.dataset.is_synthetic,
        "status": status,
        "outcome_label": outcome_label,
        "deferral_reason": deferral_reason,
        "research_signal": research_signal,
        "research_score": research_score,
        "predicted_binary": predicted_binary,
        "decision_threshold": threshold,
        "uncertainty_band": {"low": u_low, "high": u_high},
        "explanation": explanation,
        "quality": quality.to_dict(),
        "feature_highlights": feature_highlights,
        "candidate_counts": {
            "dark_candidates": int(round(feat_res.features["dark_cand_count"])),
            "bright_candidates": int(round(feat_res.features["bright_cand_count"])),
        },
        "stages": stages,
        "research_disclaimer": config.project.research_notice,
        "limitations": [
            "Educational research prototype only — never a diagnostic tool or medical device.",
            "Trained on classical OpenCV features for one binary dataset label; cannot detect other eye conditions.",
            "Dataset scores and candidate regions do not establish clinical accuracy or guide medical care.",
        ],
    }

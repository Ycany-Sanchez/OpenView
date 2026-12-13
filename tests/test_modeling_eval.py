"""Tests for model training, uncertainty deferral ("unable to assess"), and evaluation metrics."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from opensight.config import AppConfig
from opensight.data import load_splits_manifest
from opensight.evaluation import (
    compute_binary_metrics,
    load_evaluation_report,
    simulate_operating_point,
)
from opensight.modeling import analyze_image_path, compare_algorithms, load_trained_model


class _FixedProbEstimator:
    def __init__(self, prob: float) -> None:
        self.prob = prob

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        n = len(X)
        return np.column_stack([np.full(n, 1.0 - self.prob), np.full(n, self.prob)])


def test_inference_quality_rejection_returns_unable_to_assess(trained_test_config: AppConfig) -> None:
    manifest = load_splits_manifest(trained_test_config)
    loaded = load_trained_model(trained_test_config)

    degraded = next(r for r in manifest.records if r.synthetic_degradation is not None)
    res = analyze_image_path(
        degraded.image_path,
        config=trained_test_config,
        loaded_model=loaded,
        record=degraded,
        include_stage_images=True,
    )
    assert res["status"] == "unable_to_assess"
    assert res["deferral_reason"] == "quality_gate_failed"
    assert res["research_score"] is None
    assert res["quality"]["passed"] is False
    assert len(res["stages"]) == 6


def test_inference_uncertainty_band_returns_unable_to_assess(trained_test_config: AppConfig) -> None:
    manifest = load_splits_manifest(trained_test_config)
    loaded = load_trained_model(trained_test_config)
    uncertain_model = replace(loaded, estimator=_FixedProbEstimator(0.50))

    clean = next(r for r in manifest.records if r.synthetic_degradation is None)
    res = analyze_image_path(
        clean.image_path,
        config=trained_test_config,
        loaded_model=uncertain_model,
        record=clean,
        include_stage_images=False,
    )
    assert res["quality"]["passed"] is True
    assert res["status"] == "unable_to_assess"
    assert res["deferral_reason"] == "model_uncertainty_band"
    assert res["research_score"] == 0.5


def test_binary_metrics_and_evaluation_report(trained_test_config: AppConfig) -> None:
    m = compute_binary_metrics(
        y_true=[0, 0, 0, 1, 1, 1],
        y_score=[0.1, 0.2, 0.7, 0.3, 0.8, 0.9],
        threshold=0.5,
    )
    assert m["confusion_matrix"] == {"tn": 2, "fp": 1, "fn": 1, "tp": 2}
    assert m["sensitivity"] == round(2 / 3, 4)
    assert m["specificity"] == round(2 / 3, 4)
    assert m["roc_auc"] is not None
    assert len(m["roc_curve"]) >= 2

    # Graceful single-class handling
    single = compute_binary_metrics(y_true=[1, 1], y_score=[0.8, 0.9], threshold=0.5)
    assert single["roc_auc"] is None
    assert single["roc_auc_note"] is not None

    report = load_evaluation_report(trained_test_config)
    assert "do not establish clinical performance" in report["clinical_limitation_notice"].lower()
    assert report["split_integrity"]["patient_overlap_count"] == 0
    assert report["deferral_summary"]["total_samples"] > 0

    # Operating-point simulation with disabled uncertainty band assesses all quality-passing images
    sim_no_band = simulate_operating_point(
        report, decision_threshold=0.50, uncertainty_low=0.50, uncertainty_high=0.50
    )
    assert sim_no_band["deferral_summary"]["uncertain_deferred"] == 0
    assert (
        sim_no_band["deferral_summary"]["assessed_count"]
        == sim_no_band["deferral_summary"]["quality_passed"]
    )
    assert sim_no_band["operating_point"]["assessed"]["threshold"] == 0.5

    # Compare all 4 CPU algorithms on the same patient-grouped split
    bench = compare_algorithms(trained_test_config)
    assert len(bench) == 4
    assert {r["algorithm"] for r in bench} == {
        "logistic_regression",
        "random_forest",
        "extra_trees",
        "hist_gradient_boosting",
    }

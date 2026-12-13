"""Dataset evaluation with confusion matrix, sensitivity, specificity, ROC-AUC, and deferral reporting."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

import numpy as np
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve

from opensight.config import AppConfig
from opensight.data import load_splits_manifest
from opensight.exceptions import MissingDataError
from opensight.modeling.infer import analyze_image_path, load_trained_model

CLINICAL_LIMITATION_NOTICE = (
    "Results on a dataset do not establish clinical performance. These metrics reflect "
    "offline evaluation on a single configured research split (synthetic demo or retrospective "
    "public images) and must not be used to infer clinical validity, safety, or diagnostic accuracy."
)


def compute_binary_metrics(
    y_true: list[int] | np.ndarray,
    y_score: list[float] | np.ndarray,
    threshold: float = 0.50,
) -> dict[str, Any]:
    """Compute confusion matrix, sensitivity, specificity, ROC-AUC, and ROC curve points."""
    yt = np.asarray(y_true, dtype=np.int32)
    ys = np.asarray(y_score, dtype=np.float64)
    n = int(len(yt))

    if n == 0:
        return {
            "n_samples": 0,
            "n_positive": 0,
            "n_negative": 0,
            "confusion_matrix": {"tn": 0, "fp": 0, "fn": 0, "tp": 0},
            "sensitivity": None,
            "specificity": None,
            "precision": None,
            "npv": None,
            "f1_score": None,
            "accuracy": None,
            "roc_auc": None,
            "roc_auc_note": "No samples available for metric computation.",
            "roc_curve": [],
        }

    yp = (ys >= threshold).astype(np.int32)
    cm = confusion_matrix(yt, yp, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

    sensitivity = (tp / (tp + fn)) if (tp + fn) > 0 else None
    specificity = (tn / (tn + fp)) if (tn + fp) > 0 else None
    precision = (tp / (tp + fp)) if (tp + fp) > 0 else None
    npv = (tn / (tn + fn)) if (tn + fn) > 0 else None
    accuracy = (tp + tn) / n
    f1 = (
        (2.0 * tp / (2.0 * tp + fp + fn))
        if (2 * tp + fp + fn) > 0
        else None
    )

    roc_auc: float | None = None
    roc_auc_note: str | None = None
    curve_points: list[dict[str, float]] = []

    if len(np.unique(yt)) == 2:
        roc_auc = round(float(roc_auc_score(yt, ys)), 4)
        fprs, tprs, thresholds = roc_curve(yt, ys)
        for fpr_val, tpr_val, thr_val in zip(fprs, tprs, thresholds):
            thr_clean = 1.0 if np.isinf(thr_val) else float(thr_val)
            curve_points.append(
                {
                    "fpr": round(float(fpr_val), 4),
                    "tpr": round(float(tpr_val), 4),
                    "threshold": round(thr_clean, 4),
                }
            )
    else:
        roc_auc_note = "ROC-AUC requires both positive and negative classes in the evaluated subset."

    return {
        "n_samples": n,
        "n_positive": int(np.sum(yt == 1)),
        "n_negative": int(np.sum(yt == 0)),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "sensitivity": round(float(sensitivity), 4) if sensitivity is not None else None,
        "specificity": round(float(specificity), 4) if specificity is not None else None,
        "precision": round(float(precision), 4) if precision is not None else None,
        "npv": round(float(npv), 4) if npv is not None else None,
        "f1_score": round(float(f1), 4) if f1 is not None else None,
        "accuracy": round(float(accuracy), 4),
        "roc_auc": roc_auc,
        "roc_auc_note": roc_auc_note,
        "roc_curve": curve_points,
    }


def evaluate_model(config: AppConfig, split_name: str = "test") -> dict[str, Any]:
    """Evaluate trained model on the held-out split and save structured JSON report."""
    manifest = load_splits_manifest(config)
    loaded_model = load_trained_model(config)

    records = manifest.for_split(split_name)
    if not records:
        raise MissingDataError(f"Evaluation split '{split_name}' contains zero images.")

    all_qp_true: list[int] = []
    all_qp_scores: list[float] = []
    assessed_true: list[int] = []
    assessed_scores: list[float] = []

    quality_rejected = 0
    uncertain_deferred = 0
    sample_rows: list[dict[str, Any]] = []

    for rec in records:
        res = analyze_image_path(
            rec.image_path,
            config=config,
            loaded_model=loaded_model,
            record=rec,
            include_stage_images=False,
        )
        score = res["research_score"]
        deferral = res["deferral_reason"]

        if deferral == "quality_gate_failed":
            quality_rejected += 1
        elif deferral == "model_uncertainty_band":
            uncertain_deferred += 1
            assert score is not None
            all_qp_true.append(rec.binary_label)
            all_qp_scores.append(float(score))
        else:
            assert score is not None
            all_qp_true.append(rec.binary_label)
            all_qp_scores.append(float(score))
            assessed_true.append(rec.binary_label)
            assessed_scores.append(float(score))

        sample_rows.append(
            {
                "image_id": rec.image_id,
                "patient_id": rec.patient_id,
                "raw_grade": rec.raw_grade,
                "true_binary": rec.binary_label,
                "status": res["status"],
                "deferral_reason": deferral,
                "quality_passed": res["quality"]["passed"],
                "quality_score": res["quality"]["overall_score"],
                "research_score": score,
                "predicted_binary": res["predicted_binary"],
                "synthetic_degradation": rec.synthetic_degradation,
            }
        )

    total = len(records)
    quality_passed = total - quality_rejected
    assessed_count = len(assessed_true)

    threshold = config.modeling.decision_threshold
    assessed_metrics = compute_binary_metrics(assessed_true, assessed_scores, threshold=threshold)
    all_qp_metrics = compute_binary_metrics(all_qp_true, all_qp_scores, threshold=threshold)

    pos_scores = [round(s, 4) for y, s in zip(all_qp_true, all_qp_scores) if y == 1]
    neg_scores = [round(s, 4) for y, s in zip(all_qp_true, all_qp_scores) if y == 0]

    report: dict[str, Any] = {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "split_name": split_name,
        "dataset": {
            "mode": config.dataset.mode,
            "display_name": config.dataset.display_name,
            "is_synthetic": config.dataset.is_synthetic,
            "target_label_name": config.dataset.target_label_name,
            "target_label_display": config.dataset.target_label_display,
            "negative_label_display": config.dataset.negative_label_display,
        },
        "split_integrity": manifest.split_summary.to_dict() if manifest.split_summary else None,
        "decision_policy": {
            "decision_threshold": threshold,
            "uncertainty_low": config.modeling.uncertainty_low,
            "uncertainty_high": config.modeling.uncertainty_high,
        },
        "deferral_summary": {
            "total_samples": total,
            "quality_passed": quality_passed,
            "quality_rejected": quality_rejected,
            "uncertain_deferred": uncertain_deferred,
            "assessed_count": assessed_count,
            "quality_pass_rate": round(quality_passed / max(total, 1), 4),
            "coverage_rate": round(assessed_count / max(total, 1), 4),
        },
        "assessed_metrics": assessed_metrics,
        "all_quality_passing_metrics": all_qp_metrics,
        "score_distribution": {
            "positive_scores": pos_scores,
            "negative_scores": neg_scores,
        },
        "top_features": loaded_model.metadata.get("top_features", []),
        "samples": sample_rows,
        "clinical_limitation_notice": CLINICAL_LIMITATION_NOTICE,
        "research_disclaimer": config.project.research_notice,
    }

    config.artifacts.evaluation_path.parent.mkdir(parents=True, exist_ok=True)
    config.artifacts.evaluation_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def load_evaluation_report(config: AppConfig) -> dict[str, Any]:
    """Load persisted evaluation report JSON or raise MissingDataError."""
    path = config.artifacts.evaluation_path
    if not path.is_file():
        raise MissingDataError(
            f"Evaluation report not found at '{path}'. Run `opensight evaluate` first."
        )
    return json.loads(path.read_text(encoding="utf-8"))

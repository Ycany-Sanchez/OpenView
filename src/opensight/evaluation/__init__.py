"""Evaluation metrics, confusion matrix, sensitivity, specificity, and ROC-AUC."""

from opensight.evaluation.metrics import (
    compute_binary_metrics,
    evaluate_model,
    load_evaluation_report,
    simulate_operating_point,
)

__all__ = [
    "compute_binary_metrics",
    "evaluate_model",
    "load_evaluation_report",
    "simulate_operating_point",
]

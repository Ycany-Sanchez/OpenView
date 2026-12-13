"""Train and persist OpenSight's classical OpenCV + scikit-learn research classifier."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from opensight.config import AppConfig
from opensight.data import (
    DatasetManifest,
    SampleRecord,
    assign_splits,
    load_dataset,
    load_splits_manifest,
    save_splits_manifest,
)
from opensight.exceptions import MissingDataError
from opensight.vision import (
    FEATURE_DESCRIPTIONS,
    assess_quality,
    extract_fundus_features,
    load_image,
    preprocess_fundus,
)


def _build_base_pipeline(config: AppConfig, algorithm_override: str | None = None) -> Pipeline:
    m = config.modeling
    algo = (algorithm_override or m.algorithm).lower()
    if algo == "logistic_regression":
        clf = LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            random_state=m.random_seed,
        )
    elif algo == "extra_trees":
        clf = ExtraTreesClassifier(
            n_estimators=m.n_estimators,
            max_depth=m.max_depth,
            min_samples_leaf=m.min_samples_leaf,
            class_weight="balanced",
            random_state=m.random_seed,
            n_jobs=-1,
        )
    elif algo == "hist_gradient_boosting":
        clf = HistGradientBoostingClassifier(
            max_depth=m.max_depth,
            min_samples_leaf=max(2, m.min_samples_leaf),
            max_iter=min(m.n_estimators, 200),
            class_weight="balanced",
            random_state=m.random_seed,
        )
    else:
        clf = RandomForestClassifier(
            n_estimators=m.n_estimators,
            max_depth=m.max_depth,
            min_samples_leaf=m.min_samples_leaf,
            class_weight="balanced",
            random_state=m.random_seed,
            n_jobs=-1,
        )
    return Pipeline([("scaler", StandardScaler()), ("clf", clf)])


def _extract_feature_importances(fitted_pipeline: Pipeline, feature_names: list[str]) -> dict[str, float]:
    clf = fitted_pipeline.named_steps["clf"]
    if hasattr(clf, "feature_importances_"):
        raw = np.asarray(clf.feature_importances_, dtype=np.float64)
    elif hasattr(clf, "coef_"):
        raw = np.abs(np.asarray(clf.coef_[0], dtype=np.float64))
    else:
        raw = np.ones(len(feature_names), dtype=np.float64)

    total = float(raw.sum())
    if total > 0:
        raw = raw / total
    return {name: round(float(val), 6) for name, val in zip(feature_names, raw)}


def _extract_split_features(
    records: list[SampleRecord],
    config: AppConfig,
) -> tuple[np.ndarray, np.ndarray, list[SampleRecord], list[dict[str, Any]]]:
    """Run quality gate and extract OpenCV feature vectors for quality-passing images."""
    feature_names = list(FEATURE_DESCRIPTIONS.keys())
    rows: list[list[float]] = []
    labels: list[int] = []
    passed_records: list[SampleRecord] = []
    rejected: list[dict[str, Any]] = []

    for rec in records:
        img = load_image(rec.image_path, config.dataset.supported_extensions)
        qa = assess_quality(img, config.vision)
        if not qa.passed:
            rejected.append(
                {
                    "image_id": rec.image_id,
                    "split": rec.split,
                    "failure_reasons": list(qa.failure_reasons),
                }
            )
            continue

        prep = preprocess_fundus(img, config.vision, qa)
        feat_res = extract_fundus_features(prep, config.vision)
        rows.append([feat_res.features[name] for name in feature_names])
        labels.append(rec.binary_label)
        passed_records.append(rec)

    X = np.asarray(rows, dtype=np.float64) if rows else np.empty((0, len(feature_names)), dtype=np.float64)
    y = np.asarray(labels, dtype=np.int32)
    return X, y, passed_records, rejected


def train_model(config: AppConfig, manifest: DatasetManifest | None = None) -> dict[str, Any]:
    """Train the OpenSight classifier on quality-passing training samples and save artifacts."""
    if manifest is None:
        manifest = assign_splits(load_dataset(config), config)
    elif manifest.split_summary is None:
        manifest = assign_splits(manifest, config)

    save_splits_manifest(manifest, config.artifacts.splits_path)

    train_records = manifest.for_split("train")
    val_records = manifest.for_split("val")
    if not train_records:
        raise MissingDataError("Training split is empty; cannot train OpenSight model.")

    X_train, y_train, passed_train, rejected_train = _extract_split_features(train_records, config)
    if len(y_train) < 6 or len(np.unique(y_train)) < 2:
        raise MissingDataError(
            "Insufficient quality-passing samples from both classes in the training split "
            f"(found {len(y_train)} samples, classes={np.unique(y_train).tolist()})."
        )

    X_val, y_val, passed_val, rejected_val = _extract_split_features(val_records, config)

    feature_names = list(FEATURE_DESCRIPTIONS.keys())
    feature_means = {
        name: round(float(val), 6) for name, val in zip(feature_names, X_train.mean(axis=0))
    }
    feature_stds = {
        name: round(float(max(val, 1e-6)), 6) for name, val in zip(feature_names, X_train.std(axis=0))
    }

    # Fit uncalibrated base pipeline first for transparent feature importances
    base_pipeline = _build_base_pipeline(config)
    base_pipeline.fit(X_train, y_train)
    feature_importances = _extract_feature_importances(base_pipeline, feature_names)

    # Optionally calibrate probabilities via patient-grouped CV when sample counts support it
    final_model: Any = base_pipeline
    calibration_used = False
    min_class_count = int(min(np.sum(y_train == 0), np.sum(y_train == 1)))

    if config.modeling.calibrate_probabilities and min_class_count >= 6:
        n_splits = min(3, min_class_count)
        train_groups = [r.patient_id for r in passed_train]
        if all(train_groups) and len(set(train_groups)) >= n_splits:
            cv_splitter = StratifiedGroupKFold(n_splits=n_splits)
            cv_splits = list(cv_splitter.split(X_train, y_train, groups=train_groups))
        else:
            cv_splitter = StratifiedKFold(
                n_splits=n_splits, shuffle=True, random_state=config.modeling.random_seed
            )
            cv_splits = list(cv_splitter.split(X_train, y_train))

        # Only calibrate if every fold contains both classes
        if all(len(np.unique(y_train[tr])) == 2 and len(np.unique(y_train[va])) == 2 for tr, va in cv_splits):
            cal = CalibratedClassifierCV(
                estimator=_build_base_pipeline(config),
                method="sigmoid",
                cv=cv_splits,
            )
            cal.fit(X_train, y_train)
            final_model = cal
            calibration_used = True

    # Validation split sanity summary (non-clinical)
    val_summary: dict[str, Any] = {
        "total": len(val_records),
        "quality_passed": len(passed_val),
        "quality_rejected": len(rejected_val),
        "roc_auc": None,
        "uncertain_count": 0,
    }
    if len(y_val) > 0:
        val_probs = final_model.predict_proba(X_val)[:, 1]
        uncertain = (val_probs >= config.modeling.uncertainty_low) & (
            val_probs <= config.modeling.uncertainty_high
        )
        val_summary["uncertain_count"] = int(np.sum(uncertain))
        if len(np.unique(y_val)) == 2:
            val_summary["roc_auc"] = round(float(roc_auc_score(y_val, val_probs)), 4)

    top_features = sorted(
        [
            {
                "name": name,
                "importance": imp,
                "description": FEATURE_DESCRIPTIONS[name],
            }
            for name, imp in feature_importances.items()
        ],
        key=lambda item: item["importance"],
        reverse=True,
    )[:12]

    metadata: dict[str, Any] = {
        "project": config.project.name,
        "version": config.project.version,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "research_notice": config.project.research_notice,
        "dataset": {
            "mode": config.dataset.mode,
            "display_name": config.dataset.display_name,
            "is_synthetic": config.dataset.is_synthetic,
            "target_label_name": config.dataset.target_label_name,
            "target_label_display": config.dataset.target_label_display,
            "negative_label_display": config.dataset.negative_label_display,
            "label_mapping": {
                "negative_grades": list(config.dataset.negative_grades),
                "positive_grades": list(config.dataset.positive_grades),
                "binary_0": config.dataset.negative_label_display,
                "binary_1": config.dataset.target_label_display,
            },
        },
        "splits": manifest.split_summary.to_dict() if manifest.split_summary else None,
        "modeling": {
            "algorithm": config.modeling.algorithm,
            "calibrated_probabilities": calibration_used,
            "decision_threshold": config.modeling.decision_threshold,
            "uncertainty_low": config.modeling.uncertainty_low,
            "uncertainty_high": config.modeling.uncertainty_high,
            "feature_count": len(feature_names),
        },
        "quality_gate_summary": {
            "train_total": len(train_records),
            "train_quality_passed": len(passed_train),
            "train_quality_rejected": len(rejected_train),
            "val_summary": val_summary,
        },
        "feature_names": feature_names,
        "feature_means": feature_means,
        "feature_stds": feature_stds,
        "feature_importances": feature_importances,
        "top_features": top_features,
    }

    config.artifacts.output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_model, config.artifacts.model_path)
    config.artifacts.metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    return metadata


def _fit_with_optional_calibration(
    X_train: np.ndarray,
    y_train: np.ndarray,
    passed_train: list[SampleRecord],
    config: AppConfig,
    algorithm_override: str | None = None,
) -> tuple[Any, bool]:
    base_pipeline = _build_base_pipeline(config, algorithm_override=algorithm_override)
    base_pipeline.fit(X_train, y_train)
    min_class_count = int(min(np.sum(y_train == 0), np.sum(y_train == 1)))

    if config.modeling.calibrate_probabilities and min_class_count >= 6:
        n_splits = min(3, min_class_count)
        train_groups = [r.patient_id for r in passed_train]
        if all(train_groups) and len(set(train_groups)) >= n_splits:
            cv_splitter = StratifiedGroupKFold(n_splits=n_splits)
            cv_splits = list(cv_splitter.split(X_train, y_train, groups=train_groups))
        else:
            cv_splitter = StratifiedKFold(
                n_splits=n_splits, shuffle=True, random_state=config.modeling.random_seed
            )
            cv_splits = list(cv_splitter.split(X_train, y_train))

        if all(
            len(np.unique(y_train[tr])) == 2 and len(np.unique(y_train[va])) == 2
            for tr, va in cv_splits
        ):
            cal = CalibratedClassifierCV(
                estimator=_build_base_pipeline(config, algorithm_override=algorithm_override),
                method="sigmoid",
                cv=cv_splits,
            )
            cal.fit(X_train, y_train)
            return cal, True

    return base_pipeline, False


def compare_algorithms(
    config: AppConfig,
    algorithms: tuple[str, ...] = (
        "logistic_regression",
        "random_forest",
        "extra_trees",
        "hist_gradient_boosting",
    ),
) -> list[dict[str, Any]]:
    """Benchmark multiple CPU scikit-learn classifiers on the persisted patient-grouped split."""
    from opensight.evaluation.metrics import compute_binary_metrics

    manifest = load_splits_manifest(config)
    X_train, y_train, passed_train, _ = _extract_split_features(manifest.for_split("train"), config)
    X_test, y_test, _, rejected_test = _extract_split_features(manifest.for_split("test"), config)

    if len(y_train) < 6 or len(np.unique(y_train)) < 2 or len(y_test) == 0:
        raise MissingDataError("Insufficient quality-passing samples to compare algorithms.")

    results: list[dict[str, Any]] = []
    u_low = config.modeling.uncertainty_low
    u_high = config.modeling.uncertainty_high
    thr = config.modeling.decision_threshold
    total_test = len(y_test) + len(rejected_test)

    for algo in algorithms:
        model, calibrated = _fit_with_optional_calibration(
            X_train, y_train, passed_train, config, algorithm_override=algo
        )
        probs = model.predict_proba(X_test)[:, 1]
        assessed_mask = (probs < u_low) | (probs > u_high)
        m_assessed = compute_binary_metrics(y_test[assessed_mask], probs[assessed_mask], threshold=thr)
        m_all = compute_binary_metrics(y_test, probs, threshold=thr)
        results.append(
            {
                "algorithm": algo,
                "calibrated": calibrated,
                "assessed_count": int(np.sum(assessed_mask)),
                "uncertain_count": int(np.sum(~assessed_mask)),
                "quality_rejected_count": len(rejected_test),
                "coverage_rate": round(float(np.sum(assessed_mask)) / max(total_test, 1), 4),
                "assessed_sensitivity": m_assessed["sensitivity"],
                "assessed_specificity": m_assessed["specificity"],
                "assessed_roc_auc": m_assessed["roc_auc"],
                "all_qp_roc_auc": m_all["roc_auc"],
            }
        )

    return results

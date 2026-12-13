"""Dataset loading, label mapping, file validation, and patient-grouped splitting."""

from __future__ import annotations

import csv
import logging
from collections import defaultdict
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from opensight.config import AppConfig
from opensight.exceptions import ConfigurationError, MissingDataError, UnsupportedFileError

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SampleRecord:
    image_id: str
    image_path: Path
    raw_grade: int
    binary_label: int
    label_name: str
    patient_id: str | None = None
    split: str | None = None
    eye_side: str | None = None
    is_synthetic: bool = False
    synthetic_degradation: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "image_id": self.image_id,
            "image_path": str(self.image_path),
            "raw_grade": self.raw_grade,
            "binary_label": self.binary_label,
            "label_name": self.label_name,
            "patient_id": self.patient_id,
            "split": self.split,
            "eye_side": self.eye_side,
            "is_synthetic": self.is_synthetic,
            "synthetic_degradation": self.synthetic_degradation,
        }


@dataclass(frozen=True)
class SplitSummary:
    strategy: str
    patient_grouping_used: bool
    patient_overlap_count: int
    warning: str | None
    counts_by_split: dict[str, dict[str, int]]
    patients_by_split: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "strategy": self.strategy,
            "patient_grouping_used": self.patient_grouping_used,
            "patient_overlap_count": self.patient_overlap_count,
            "warning": self.warning,
            "counts_by_split": self.counts_by_split,
            "patients_by_split": self.patients_by_split,
        }


@dataclass(frozen=True)
class DatasetManifest:
    mode: str
    display_name: str
    is_synthetic: bool
    records: tuple[SampleRecord, ...]
    split_summary: SplitSummary | None = None

    def by_id(self) -> dict[str, SampleRecord]:
        return {rec.image_id: rec for rec in self.records}

    def for_split(self, split_name: str) -> list[SampleRecord]:
        return [rec for rec in self.records if rec.split == split_name]


def map_grade_to_binary(raw_grade: int, config: AppConfig) -> tuple[int, str]:
    """Map an ICDR severity grade to the single configured binary research label."""
    if raw_grade in config.dataset.positive_grades:
        return 1, config.dataset.target_label_name
    if raw_grade in config.dataset.negative_grades:
        return 0, "non_referable"
    valid = sorted(set(config.dataset.negative_grades) | set(config.dataset.positive_grades))
    raise ConfigurationError(
        f"Unexpected label grade '{raw_grade}' in dataset CSV. Expected one of {valid}."
    )


def resolve_image_file(
    images_dir: Path,
    image_id: str,
    supported_extensions: tuple[str, ...],
) -> Path:
    """Resolve an image ID to a validated file inside `images_dir`."""
    direct_candidate = images_dir / image_id
    if direct_candidate.suffix:
        ext = direct_candidate.suffix.lower()
        if ext not in supported_extensions:
            raise UnsupportedFileError(
                f"Unsupported image extension '{ext}' for '{image_id}'. "
                f"Supported formats: {', '.join(supported_extensions)}."
            )
        if not direct_candidate.is_file():
            raise MissingDataError(
                f"Image file listed in labels CSV is missing: {direct_candidate}"
            )
        return direct_candidate

    for ext in supported_extensions:
        candidate = images_dir / f"{image_id}{ext}"
        if candidate.is_file():
            return candidate
        candidate_upper = images_dir / f"{image_id}{ext.upper()}"
        if candidate_upper.is_file():
            return candidate_upper

    # Check whether a file with the same stem exists but with an unsupported extension
    for match in images_dir.glob(f"{image_id}.*"):
        if match.is_file() and match.suffix.lower() not in supported_extensions:
            raise UnsupportedFileError(
                f"Unsupported file format '{match.suffix}' for image ID '{image_id}' ({match.name}). "
                f"Supported formats: {', '.join(supported_extensions)}."
            )

    raise MissingDataError(
        f"Image file for ID '{image_id}' was not found in '{images_dir}' "
        f"(checked extensions: {', '.join(supported_extensions)})."
    )


def load_dataset(config: AppConfig) -> DatasetManifest:
    """Load and validate dataset metadata, labels, and image paths from config."""
    labels_csv = config.dataset.labels_csv
    images_dir = config.dataset.images_dir

    if not labels_csv.is_file():
        hint = (
            "Run `opensight generate-demo` to create the local synthetic demo dataset."
            if config.dataset.is_synthetic
            else "Obtain the de-identified public dataset as documented in README.md and verify dataset.labels_csv in config."
        )
        raise MissingDataError(f"Labels CSV not found: {labels_csv}. {hint}")

    if not images_dir.is_dir():
        hint = (
            "Run `opensight generate-demo` to create the local synthetic demo images."
            if config.dataset.is_synthetic
            else "Verify dataset.images_dir in your configuration YAML."
        )
        raise MissingDataError(f"Images directory not found: {images_dir}. {hint}")

    records: list[SampleRecord] = []
    seen_ids: set[str] = set()

    with labels_csv.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None:
            raise MissingDataError(f"Labels CSV '{labels_csv}' is empty or missing a header row.")

        missing_cols = [
            col
            for col in (config.dataset.id_column, config.dataset.label_column)
            if col not in reader.fieldnames
        ]
        if missing_cols:
            raise ConfigurationError(
                f"Labels CSV '{labels_csv}' is missing required columns {missing_cols}. "
                f"Found columns: {reader.fieldnames}."
            )

        has_patient_col = config.dataset.patient_id_column in reader.fieldnames

        for row_idx, row in enumerate(reader, start=2):
            image_id = (row.get(config.dataset.id_column) or "").strip()
            raw_label_str = (row.get(config.dataset.label_column) or "").strip()
            if not image_id:
                raise ConfigurationError(f"Empty image ID at row {row_idx} in '{labels_csv}'.")
            if image_id in seen_ids:
                raise ConfigurationError(f"Duplicate image ID '{image_id}' at row {row_idx} in '{labels_csv}'.")
            seen_ids.add(image_id)

            try:
                raw_grade = int(raw_label_str)
            except ValueError as exc:
                raise ConfigurationError(
                    f"Invalid integer grade '{raw_label_str}' for image '{image_id}' at row {row_idx}."
                ) from exc

            binary_label, label_name = map_grade_to_binary(raw_grade, config)
            image_path = resolve_image_file(images_dir, image_id, config.dataset.supported_extensions)

            patient_id: str | None = None
            if has_patient_col:
                raw_pid = (row.get(config.dataset.patient_id_column) or "").strip()
                patient_id = raw_pid or None

            is_syn_cell = (row.get("is_synthetic") or "").strip().lower()
            is_synthetic = config.dataset.is_synthetic or is_syn_cell == "true"

            degradation_hint = (row.get("synthetic_degradation") or "").strip() or None
            if degradation_hint == "none":
                degradation_hint = None

            eye_side = (row.get("eye_side") or "").strip() or None

            records.append(
                SampleRecord(
                    image_id=image_id,
                    image_path=image_path,
                    raw_grade=raw_grade,
                    binary_label=binary_label,
                    label_name=label_name,
                    patient_id=patient_id,
                    eye_side=eye_side,
                    is_synthetic=is_synthetic,
                    synthetic_degradation=degradation_hint,
                )
            )

    if not records:
        raise MissingDataError(f"Labels CSV '{labels_csv}' contains zero data rows.")

    return DatasetManifest(
        mode=config.dataset.mode,
        display_name=config.dataset.display_name,
        is_synthetic=config.dataset.is_synthetic,
        records=tuple(records),
    )


def verify_no_patient_leakage(records: list[SampleRecord] | tuple[SampleRecord, ...]) -> int:
    """Return count of patient IDs that appear across more than one split."""
    patient_splits: dict[str, set[str]] = defaultdict(set)
    for rec in records:
        if rec.patient_id and rec.split:
            patient_splits[rec.patient_id].add(rec.split)
    leaked = [pid for pid, sp_set in patient_splits.items() if len(sp_set) > 1]
    return len(leaked)


def _greedy_stratified_group_assign(
    groups: list[tuple[str, list[SampleRecord], int]],
    ratios: dict[str, float],
    seed: int,
) -> dict[str, str]:
    """Assign whole groups to train/val/test while preserving class balance and ratios."""
    rng = np.random.default_rng(seed)
    split_names = ["train", "val", "test"]

    # Partition groups by group-level binary stratum (0 or 1)
    by_stratum: dict[int, list[tuple[str, list[SampleRecord], int]]] = defaultdict(list)
    for g in groups:
        by_stratum[g[2]].append(g)

    group_to_split: dict[str, str] = {}

    for stratum, stratum_groups in sorted(by_stratum.items()):
        order = rng.permutation(len(stratum_groups))
        shuffled = [stratum_groups[int(i)] for i in order]
        # Sort larger groups first (with tie-breaking from random permutation) for tighter balance
        shuffled.sort(key=lambda item: len(item[1]), reverse=True)

        total_items = sum(len(item[1]) for item in shuffled)
        target_counts = {name: total_items * ratios[name] for name in split_names}
        current_counts = {name: 0 for name in split_names}

        for group_id, group_records, _ in shuffled:
            # Prefer splits with the largest remaining proportional deficit
            best_split = max(
                split_names,
                key=lambda s: (target_counts[s] - current_counts[s]) / max(ratios[s], 1e-6),
            )
            group_to_split[group_id] = best_split
            current_counts[best_split] += len(group_records)

    return group_to_split


def assign_splits(manifest: DatasetManifest, config: AppConfig) -> DatasetManifest:
    """Assign train/val/test splits, keeping all images from a patient in a single split when available."""
    records = list(manifest.records)
    ratios = {
        "train": config.splits.train_ratio,
        "val": config.splits.val_ratio,
        "test": config.splits.test_ratio,
    }

    records_with_pid = sum(1 for r in records if r.patient_id)
    use_patient_groups = (
        config.splits.require_patient_grouping_when_available
        and records_with_pid == len(records)
        and len({r.patient_id for r in records}) >= 3
    )

    warning: str | None = None

    if use_patient_groups:
        grouped: dict[str, list[SampleRecord]] = defaultdict(list)
        for rec in records:
            assert rec.patient_id is not None
            grouped[rec.patient_id].append(rec)

        groups = [
            (pid, grp_recs, max(r.binary_label for r in grp_recs))
            for pid, grp_recs in sorted(grouped.items())
        ]
        group_to_split = _greedy_stratified_group_assign(groups, ratios, config.splits.random_seed)
        assigned = [
            replace(rec, split=group_to_split[rec.patient_id])  # type: ignore[index]
            for rec in records
        ]
        strategy = "patient_grouped_stratified"
    else:
        if records_with_pid == 0:
            warning = (
                "No patient_id column was available in the dataset CSV; fell back to stratified "
                "image-level splitting. Same-person separation cannot be guaranteed without patient IDs."
            )
        else:
            warning = (
                f"Only {records_with_pid}/{len(records)} records had patient IDs; fell back to "
                "stratified image-level splitting."
            )
        logger.warning(warning)

        # Treat each image as its own singleton group so the same stratified allocator works cleanly
        singleton_groups = [(rec.image_id, [rec], rec.binary_label) for rec in records]
        group_to_split = _greedy_stratified_group_assign(
            singleton_groups, ratios, config.splits.random_seed
        )
        assigned = [replace(rec, split=group_to_split[rec.image_id]) for rec in records]
        strategy = "stratified_image_level_fallback"

    overlap_count = verify_no_patient_leakage(assigned) if use_patient_groups else 0
    if overlap_count > 0:
        raise RuntimeError(f"Patient leakage detected across splits ({overlap_count} overlapping patients).")

    counts_by_split: dict[str, dict[str, int]] = {}
    patients_by_split: dict[str, int] = {}
    for split_name in ("train", "val", "test"):
        subset = [r for r in assigned if r.split == split_name]
        counts_by_split[split_name] = {
            "total": len(subset),
            "positive": sum(1 for r in subset if r.binary_label == 1),
            "negative": sum(1 for r in subset if r.binary_label == 0),
        }
        patients_by_split[split_name] = len({r.patient_id for r in subset if r.patient_id})

    summary = SplitSummary(
        strategy=strategy,
        patient_grouping_used=use_patient_groups,
        patient_overlap_count=overlap_count,
        warning=warning,
        counts_by_split=counts_by_split,
        patients_by_split=patients_by_split,
    )

    return DatasetManifest(
        mode=manifest.mode,
        display_name=manifest.display_name,
        is_synthetic=manifest.is_synthetic,
        records=tuple(assigned),
        split_summary=summary,
    )


def save_splits_manifest(manifest: DatasetManifest, path: Path) -> Path:
    """Persist split assignments to CSV for auditability and reproducibility."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "image_id",
        "split",
        "raw_grade",
        "binary_label",
        "label_name",
        "patient_id",
        "eye_side",
        "is_synthetic",
        "synthetic_degradation",
    ]
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for rec in manifest.records:
            writer.writerow(
                {
                    "image_id": rec.image_id,
                    "split": rec.split or "",
                    "raw_grade": rec.raw_grade,
                    "binary_label": rec.binary_label,
                    "label_name": rec.label_name,
                    "patient_id": rec.patient_id or "",
                    "eye_side": rec.eye_side or "",
                    "is_synthetic": "true" if rec.is_synthetic else "false",
                    "synthetic_degradation": rec.synthetic_degradation or "",
                }
            )
    return path


def load_splits_manifest(config: AppConfig) -> DatasetManifest:
    """Load dataset and restore saved splits if present, otherwise compute deterministically."""
    base = load_dataset(config)
    splits_path = config.artifacts.splits_path
    if not splits_path.is_file():
        return assign_splits(base, config)

    split_lookup: dict[str, str] = {}
    with splits_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            img_id = (row.get("image_id") or "").strip()
            sp = (row.get("split") or "").strip()
            if img_id and sp:
                split_lookup[img_id] = sp

    if set(split_lookup.keys()) != {r.image_id for r in base.records}:
        return assign_splits(base, config)

    restored = [replace(rec, split=split_lookup[rec.image_id]) for rec in base.records]
    records_with_pid = sum(1 for r in restored if r.patient_id)
    overlap = verify_no_patient_leakage(restored) if records_with_pid == len(restored) else 0
    use_groups = records_with_pid == len(restored) and overlap == 0

    counts_by_split: dict[str, dict[str, int]] = {}
    patients_by_split: dict[str, int] = {}
    for split_name in ("train", "val", "test"):
        subset = [r for r in restored if r.split == split_name]
        counts_by_split[split_name] = {
            "total": len(subset),
            "positive": sum(1 for r in subset if r.binary_label == 1),
            "negative": sum(1 for r in subset if r.binary_label == 0),
        }
        patients_by_split[split_name] = len({r.patient_id for r in subset if r.patient_id})

    warning = None if use_groups else (
        "Loaded splits without full patient_id coverage; same-person separation could not be verified."
    )
    summary = SplitSummary(
        strategy="patient_grouped_stratified" if use_groups else "stratified_image_level_fallback",
        patient_grouping_used=use_groups,
        patient_overlap_count=overlap,
        warning=warning,
        counts_by_split=counts_by_split,
        patients_by_split=patients_by_split,
    )
    return DatasetManifest(
        mode=base.mode,
        display_name=base.display_name,
        is_synthetic=base.is_synthetic,
        records=tuple(restored),
        split_summary=summary,
    )

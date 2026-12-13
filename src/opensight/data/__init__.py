"""Data loading, label mapping, patient-grouped splitting, and synthetic demo generation."""

from opensight.data.loader import (
    DatasetManifest,
    SampleRecord,
    SplitSummary,
    assign_splits,
    load_dataset,
    load_splits_manifest,
    save_splits_manifest,
    verify_no_patient_leakage,
)
from opensight.data.synthetic import generate_synthetic_dataset

__all__ = [
    "DatasetManifest",
    "SampleRecord",
    "SplitSummary",
    "assign_splits",
    "generate_synthetic_dataset",
    "load_dataset",
    "load_splits_manifest",
    "save_splits_manifest",
    "verify_no_patient_leakage",
]

"""Tests for configuration validation, dataset loading, error handling, and patient-grouped splits."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from opensight.config import AppConfig, load_config
from opensight.data import assign_splits, load_dataset, verify_no_patient_leakage
from opensight.data.loader import map_grade_to_binary
from opensight.exceptions import ConfigurationError, MissingDataError, UnsupportedFileError


def test_label_mapping_aptos_grades(trained_test_config: AppConfig) -> None:
    assert map_grade_to_binary(0, trained_test_config) == (0, "non_referable")
    assert map_grade_to_binary(1, trained_test_config) == (0, "non_referable")
    assert map_grade_to_binary(2, trained_test_config) == (1, "referable_dr")
    assert map_grade_to_binary(3, trained_test_config) == (1, "referable_dr")
    assert map_grade_to_binary(4, trained_test_config) == (1, "referable_dr")

    with pytest.raises(ConfigurationError, match="Unexpected label grade"):
        map_grade_to_binary(9, trained_test_config)


def test_patient_grouped_splits_have_zero_leakage(trained_test_config: AppConfig) -> None:
    manifest = assign_splits(load_dataset(trained_test_config), trained_test_config)
    summary = manifest.split_summary
    assert summary is not None
    assert summary.patient_grouping_used is True
    assert summary.patient_overlap_count == 0
    assert summary.warning is None
    assert verify_no_patient_leakage(manifest.records) == 0

    for split_name in ("train", "val", "test"):
        counts = summary.counts_by_split[split_name]
        assert counts["total"] > 0
        assert counts["positive"] > 0
        assert counts["negative"] > 0


def test_split_fallback_warns_when_patient_ids_missing(trained_test_config: AppConfig) -> None:
    base = load_dataset(trained_test_config)
    no_pid_records = tuple(replace(r, patient_id=None) for r in base.records)
    manifest_no_pid = replace(base, records=no_pid_records)

    split_manifest = assign_splits(manifest_no_pid, trained_test_config)
    assert split_manifest.split_summary is not None
    assert split_manifest.split_summary.patient_grouping_used is False
    assert split_manifest.split_summary.warning is not None
    assert "patient_id" in split_manifest.split_summary.warning


def test_missing_data_raises_actionable_error(tmp_path: Path) -> None:
    base_raw = yaml.safe_load(load_config().config_path.read_text(encoding="utf-8"))
    base_raw["dataset"]["labels_csv"] = str(tmp_path / "does_not_exist.csv")
    base_raw["dataset"]["images_dir"] = str(tmp_path / "missing_images")
    cfg_file = tmp_path / "missing.yaml"
    cfg_file.write_text(yaml.safe_dump(base_raw), encoding="utf-8")

    cfg = load_config(cfg_file)
    with pytest.raises(MissingDataError, match="Labels CSV not found"):
        load_dataset(cfg)


def test_unsupported_image_extension_raises_error(tmp_path: Path) -> None:
    images_dir = tmp_path / "images"
    images_dir.mkdir()
    bad_file = images_dir / "sample_bad.bmp"
    cv2.imwrite(str(bad_file), np.zeros((64, 64, 3), dtype=np.uint8))

    labels_csv = tmp_path / "labels.csv"
    labels_csv.write_text("id_code,diagnosis\nsample_bad,0\n", encoding="utf-8")

    base_raw = yaml.safe_load(load_config().config_path.read_text(encoding="utf-8"))
    base_raw["dataset"]["labels_csv"] = str(labels_csv)
    base_raw["dataset"]["images_dir"] = str(images_dir)
    cfg_file = tmp_path / "unsupported.yaml"
    cfg_file.write_text(yaml.safe_dump(base_raw), encoding="utf-8")

    cfg = load_config(cfg_file)
    with pytest.raises(UnsupportedFileError, match="Unsupported file format"):
        load_dataset(cfg)

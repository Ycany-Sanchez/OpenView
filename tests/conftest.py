"""Shared pytest fixtures creating an isolated synthetic OpenSight workspace."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from opensight.config import AppConfig, load_config
from opensight.data import generate_synthetic_dataset
from opensight.evaluation import evaluate_model
from opensight.modeling import train_model


@pytest.fixture(scope="session")
def test_config_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("opensight_suite")
    base_cfg = load_config()
    raw = yaml.safe_load(base_cfg.config_path.read_text(encoding="utf-8"))

    raw["dataset"]["data_dir"] = str(root / "data" / "synthetic_demo")
    raw["dataset"]["images_dir"] = str(root / "data" / "synthetic_demo" / "images")
    raw["dataset"]["labels_csv"] = str(root / "data" / "synthetic_demo" / "labels.csv")
    raw["dataset"]["synthetic"]["num_patients"] = 28
    raw["dataset"]["synthetic"]["images_per_patient_min"] = 2
    raw["dataset"]["synthetic"]["images_per_patient_max"] = 3
    raw["dataset"]["synthetic"]["image_size"] = 256
    raw["dataset"]["synthetic"]["degraded_fraction"] = 0.18
    raw["dataset"]["synthetic"]["random_seed"] = 7

    raw["vision"]["target_size"] = 256
    raw["vision"]["focus_resize_width"] = 256
    raw["vision"]["rim_erosion_px"] = 8
    raw["vision"]["features"]["shade_median_kernel"] = 31

    raw["modeling"]["n_estimators"] = 60
    raw["modeling"]["random_seed"] = 7

    art_dir = root / "artifacts"
    raw["artifacts"]["output_dir"] = str(art_dir)
    raw["artifacts"]["model_path"] = str(art_dir / "model.joblib")
    raw["artifacts"]["metadata_path"] = str(art_dir / "model_meta.json")
    raw["artifacts"]["splits_path"] = str(art_dir / "splits.csv")
    raw["artifacts"]["evaluation_path"] = str(art_dir / "evaluation_report.json")

    cfg_path = root / "test_config.yaml"
    cfg_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return cfg_path


@pytest.fixture(scope="session")
def trained_test_config(test_config_path: Path) -> AppConfig:
    cfg = load_config(test_config_path)
    generate_synthetic_dataset(cfg, overwrite=True)
    train_model(cfg)
    evaluate_model(cfg, split_name="test")
    return cfg

"""Typed YAML configuration loader keeping paths and parameters out of source code."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from opensight.exceptions import ConfigurationError

ENV_CONFIG_KEY = "OPENSIGHT_CONFIG"
DEFAULT_CONFIG_RELPATH = Path("config/default.yaml")


@dataclass(frozen=True)
class ProjectConfig:
    name: str
    version: str
    research_notice: str


@dataclass(frozen=True)
class SyntheticConfig:
    num_patients: int
    images_per_patient_min: int
    images_per_patient_max: int
    image_size: int
    degraded_fraction: float
    random_seed: int


@dataclass(frozen=True)
class DatasetConfig:
    mode: str
    display_name: str
    is_synthetic: bool
    data_dir: Path
    images_dir: Path
    labels_csv: Path
    id_column: str
    label_column: str
    patient_id_column: str
    supported_extensions: tuple[str, ...]
    target_label_name: str
    target_label_display: str
    negative_label_display: str
    positive_grades: tuple[int, ...]
    negative_grades: tuple[int, ...]
    synthetic: SyntheticConfig


@dataclass(frozen=True)
class SplitsConfig:
    train_ratio: float
    val_ratio: float
    test_ratio: float
    random_seed: int
    require_patient_grouping_when_available: bool


@dataclass(frozen=True)
class QualityConfig:
    min_image_dim: int
    min_laplacian_var: float
    focus_poor: float
    focus_good: float
    min_brightness: float
    max_brightness: float
    exposure_good_low: float
    exposure_good_high: float
    max_dark_pixel_fraction: float
    max_bright_pixel_fraction: float
    min_fov_area_ratio: float
    max_fov_area_ratio: float
    max_aspect_ratio: float
    min_circularity: float
    max_center_offset_ratio: float


@dataclass(frozen=True)
class FeatureConfig:
    shade_median_kernel: int
    dark_k_sigma: float
    bright_k_sigma: float
    min_candidate_area: int
    max_candidate_area: int
    small_candidate_max_area: int
    max_dark_elongation: float
    min_dark_solidity: float


@dataclass(frozen=True)
class VisionConfig:
    fov_min_intensity: int
    morph_kernel_size: int
    rim_erosion_px: int
    target_size: int
    focus_resize_width: int
    clahe_clip_limit: float
    clahe_tile_grid_size: int
    illumination_sigma_fraction: float
    quality: QualityConfig
    features: FeatureConfig


@dataclass(frozen=True)
class ModelingConfig:
    algorithm: str
    random_seed: int
    n_estimators: int
    max_depth: int
    min_samples_leaf: int
    calibrate_probabilities: bool
    decision_threshold: float
    uncertainty_low: float
    uncertainty_high: float


@dataclass(frozen=True)
class ArtifactsConfig:
    output_dir: Path
    model_path: Path
    metadata_path: Path
    splits_path: Path
    evaluation_path: Path


@dataclass(frozen=True)
class ServerConfig:
    host: str
    port: int
    auto_bootstrap_demo: bool


@dataclass(frozen=True)
class AppConfig:
    project_root: Path
    config_path: Path
    project: ProjectConfig
    dataset: DatasetConfig
    splits: SplitsConfig
    vision: VisionConfig
    modeling: ModelingConfig
    artifacts: ArtifactsConfig
    server: ServerConfig
    raw: dict[str, Any] = field(default_factory=dict, repr=False)


def find_project_root(start: Path | None = None) -> Path:
    """Locate repository root containing pyproject.toml or config/."""
    candidates = [start or Path.cwd(), Path(__file__).resolve().parent.parent.parent]
    for candidate in candidates:
        cur = candidate.resolve()
        for parent in (cur, *cur.parents):
            if (parent / "pyproject.toml").is_file() or (parent / "config").is_dir():
                return parent
    return Path.cwd().resolve()


def _resolve_path(root: Path, value: str | Path) -> Path:
    p = Path(value)
    return p if p.is_absolute() else (root / p).resolve()


def _require_section(data: dict[str, Any], key: str) -> dict[str, Any]:
    val = data.get(key)
    if not isinstance(val, dict):
        raise ConfigurationError(f"Missing or invalid configuration section '{key}'.")
    return val


def load_config(config_path: str | Path | None = None) -> AppConfig:
    """Load and validate OpenSight configuration from YAML."""
    project_root = find_project_root()

    if config_path is None:
        env_path = os.environ.get(ENV_CONFIG_KEY)
        resolved_cfg = _resolve_path(project_root, env_path) if env_path else (project_root / DEFAULT_CONFIG_RELPATH)
    else:
        resolved_cfg = _resolve_path(project_root, config_path)

    if not resolved_cfg.is_file():
        raise ConfigurationError(
            f"Configuration file not found: {resolved_cfg}. "
            f"Pass --config <path> or set {ENV_CONFIG_KEY}."
        )

    try:
        raw = yaml.safe_load(resolved_cfg.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigurationError(f"Failed to parse YAML config '{resolved_cfg}': {exc}") from exc

    if not isinstance(raw, dict):
        raise ConfigurationError(f"Configuration file '{resolved_cfg}' must contain a YAML mapping.")

    proj = _require_section(raw, "project")
    ds = _require_section(raw, "dataset")
    syn = _require_section(ds, "synthetic")
    sp = _require_section(raw, "splits")
    vis = _require_section(raw, "vision")
    qual = _require_section(vis, "quality")
    feat = _require_section(vis, "features")
    mod = _require_section(raw, "modeling")
    art = _require_section(raw, "artifacts")
    srv = _require_section(raw, "server")

    total_ratio = float(sp["train_ratio"]) + float(sp["val_ratio"]) + float(sp["test_ratio"])
    if abs(total_ratio - 1.0) > 1e-6:
        raise ConfigurationError(
            f"Split ratios must sum to 1.0 (got {total_ratio:.4f})."
        )

    u_low = float(mod["uncertainty_low"])
    u_high = float(mod["uncertainty_high"])
    if not (0.0 <= u_low < u_high <= 1.0):
        raise ConfigurationError(
            f"Modeling uncertainty band must satisfy 0 <= uncertainty_low < uncertainty_high <= 1 "
            f"(got [{u_low}, {u_high}])."
        )

    algorithm = str(mod["algorithm"]).lower()
    valid_algorithms = {"random_forest", "logistic_regression", "extra_trees", "hist_gradient_boosting"}
    if algorithm not in valid_algorithms:
        raise ConfigurationError(
            f"Unsupported modeling.algorithm '{algorithm}'. "
            "Choose one of: random_forest, logistic_regression, extra_trees, hist_gradient_boosting."
        )

    pos_grades = tuple(int(g) for g in ds["positive_grades"])
    neg_grades = tuple(int(g) for g in ds["negative_grades"])
    if set(pos_grades) & set(neg_grades):
        raise ConfigurationError(
            f"Overlap detected between positive_grades {pos_grades} and negative_grades {neg_grades}."
        )

    return AppConfig(
        project_root=project_root,
        config_path=resolved_cfg,
        project=ProjectConfig(
            name=str(proj["name"]),
            version=str(proj["version"]),
            research_notice=str(proj["research_notice"]),
        ),
        dataset=DatasetConfig(
            mode=str(ds["mode"]),
            display_name=str(ds["display_name"]),
            is_synthetic=bool(ds["is_synthetic"]),
            data_dir=_resolve_path(project_root, ds["data_dir"]),
            images_dir=_resolve_path(project_root, ds["images_dir"]),
            labels_csv=_resolve_path(project_root, ds["labels_csv"]),
            id_column=str(ds["id_column"]),
            label_column=str(ds["label_column"]),
            patient_id_column=str(ds["patient_id_column"]),
            supported_extensions=tuple(str(ext).lower() for ext in ds["supported_extensions"]),
            target_label_name=str(ds["target_label_name"]),
            target_label_display=str(ds["target_label_display"]),
            negative_label_display=str(ds["negative_label_display"]),
            positive_grades=pos_grades,
            negative_grades=neg_grades,
            synthetic=SyntheticConfig(
                num_patients=int(syn["num_patients"]),
                images_per_patient_min=int(syn["images_per_patient_min"]),
                images_per_patient_max=int(syn["images_per_patient_max"]),
                image_size=int(syn["image_size"]),
                degraded_fraction=float(syn["degraded_fraction"]),
                random_seed=int(syn["random_seed"]),
            ),
        ),
        splits=SplitsConfig(
            train_ratio=float(sp["train_ratio"]),
            val_ratio=float(sp["val_ratio"]),
            test_ratio=float(sp["test_ratio"]),
            random_seed=int(sp["random_seed"]),
            require_patient_grouping_when_available=bool(sp["require_patient_grouping_when_available"]),
        ),
        vision=VisionConfig(
            fov_min_intensity=int(vis["fov_min_intensity"]),
            morph_kernel_size=int(vis["morph_kernel_size"]),
            rim_erosion_px=int(vis["rim_erosion_px"]),
            target_size=int(vis["target_size"]),
            focus_resize_width=int(vis["focus_resize_width"]),
            clahe_clip_limit=float(vis["clahe_clip_limit"]),
            clahe_tile_grid_size=int(vis["clahe_tile_grid_size"]),
            illumination_sigma_fraction=float(vis["illumination_sigma_fraction"]),
            quality=QualityConfig(
                min_image_dim=int(qual.get("min_image_dim", 256)),
                min_laplacian_var=float(qual["min_laplacian_var"]),
                focus_poor=float(qual["focus_poor"]),
                focus_good=float(qual["focus_good"]),
                min_brightness=float(qual["min_brightness"]),
                max_brightness=float(qual["max_brightness"]),
                exposure_good_low=float(qual["exposure_good_low"]),
                exposure_good_high=float(qual["exposure_good_high"]),
                max_dark_pixel_fraction=float(qual["max_dark_pixel_fraction"]),
                max_bright_pixel_fraction=float(qual["max_bright_pixel_fraction"]),
                min_fov_area_ratio=float(qual["min_fov_area_ratio"]),
                max_fov_area_ratio=float(qual["max_fov_area_ratio"]),
                max_aspect_ratio=float(qual["max_aspect_ratio"]),
                min_circularity=float(qual["min_circularity"]),
                max_center_offset_ratio=float(qual["max_center_offset_ratio"]),
            ),
            features=FeatureConfig(
                shade_median_kernel=int(feat["shade_median_kernel"]),
                dark_k_sigma=float(feat["dark_k_sigma"]),
                bright_k_sigma=float(feat["bright_k_sigma"]),
                min_candidate_area=int(feat["min_candidate_area"]),
                max_candidate_area=int(feat["max_candidate_area"]),
                small_candidate_max_area=int(feat["small_candidate_max_area"]),
                max_dark_elongation=float(feat["max_dark_elongation"]),
                min_dark_solidity=float(feat["min_dark_solidity"]),
            ),
        ),
        modeling=ModelingConfig(
            algorithm=algorithm,
            random_seed=int(mod["random_seed"]),
            n_estimators=int(mod["n_estimators"]),
            max_depth=int(mod["max_depth"]),
            min_samples_leaf=int(mod["min_samples_leaf"]),
            calibrate_probabilities=bool(mod["calibrate_probabilities"]),
            decision_threshold=float(mod["decision_threshold"]),
            uncertainty_low=u_low,
            uncertainty_high=u_high,
        ),
        artifacts=ArtifactsConfig(
            output_dir=_resolve_path(project_root, art["output_dir"]),
            model_path=_resolve_path(project_root, art["model_path"]),
            metadata_path=_resolve_path(project_root, art["metadata_path"]),
            splits_path=_resolve_path(project_root, art["splits_path"]),
            evaluation_path=_resolve_path(project_root, art["evaluation_path"]),
        ),
        server=ServerConfig(
            host=str(srv["host"]),
            port=int(srv["port"]),
            auto_bootstrap_demo=bool(srv["auto_bootstrap_demo"]),
        ),
        raw=raw,
    )

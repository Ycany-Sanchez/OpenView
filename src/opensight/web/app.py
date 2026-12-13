"""FastAPI application exposing OpenSight's local research workbench and REST endpoints."""

from __future__ import annotations

import csv
import io
import json
import re
import threading
from pathlib import Path
from typing import Any

import cv2
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from opensight.config import AppConfig, load_config
from opensight.data import (
    DatasetManifest,
    SampleRecord,
    generate_synthetic_dataset,
    load_splits_manifest,
)
from opensight.evaluation import evaluate_model, load_evaluation_report, simulate_operating_point
from opensight.exceptions import (
    ConfigurationError,
    MissingDataError,
    ModelNotTrainedError,
    OpenSightError,
    UnreadableImageError,
    UnsupportedFileError,
)
from opensight.modeling import LoadedModel, analyze_image_path, load_trained_model, train_model
from opensight.vision import (
    assess_quality,
    encode_image_data_uri,
    extract_fundus_features,
    load_image,
    preprocess_fundus,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"
_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _safe_filename_part(value: str) -> str:
    cleaned = _SAFE_FILENAME_RE.sub("_", value).strip("._")
    return cleaned or "sample"


class SimulateThresholdRequest(BaseModel):
    decision_threshold: float = Field(..., ge=0.0, le=1.0)
    uncertainty_low: float = Field(..., ge=0.0, le=1.0)
    uncertainty_high: float = Field(..., ge=0.0, le=1.0)


class WorkbenchState:
    """In-memory cache for dataset manifest, quality previews, trained model, and hero specimen."""

    def __init__(self, config: AppConfig, bootstrap_demo: bool = True) -> None:
        self.config = config
        self.bootstrap_demo = bootstrap_demo
        self._lock = threading.RLock()
        self._manifest: DatasetManifest | None = None
        self._model: LoadedModel | None = None
        self._sample_catalog: list[dict[str, Any]] | None = None
        self._hero_specimen: dict[str, Any] | None = None

        if self.bootstrap_demo and config.dataset.is_synthetic and config.server.auto_bootstrap_demo:
            self._bootstrap_synthetic_demo()

    def _bootstrap_synthetic_demo(self) -> None:
        if not self.config.dataset.labels_csv.is_file():
            generate_synthetic_dataset(self.config, overwrite=False)
        if not self.config.artifacts.model_path.is_file():
            train_model(self.config)
        if not self.config.artifacts.evaluation_path.is_file():
            evaluate_model(self.config, split_name="test")

    def get_manifest(self) -> DatasetManifest:
        if self._manifest is None:
            with self._lock:
                if self._manifest is None:
                    self._manifest = load_splits_manifest(self.config)
        return self._manifest

    def get_model(self) -> LoadedModel:
        if self._model is None:
            with self._lock:
                if self._model is None:
                    self._model = load_trained_model(self.config)
        return self._model

    def get_record(self, image_id: str) -> SampleRecord:
        manifest = self.get_manifest()
        lookup = manifest.by_id()
        rec = lookup.get(image_id)
        if rec is None:
            raise MissingDataError(
                f"Sample '{image_id}' was not found in the active dataset ({manifest.display_name})."
            )
        return rec

    def get_sample_catalog(self) -> list[dict[str, Any]]:
        if self._sample_catalog is not None:
            return self._sample_catalog

        with self._lock:
            if self._sample_catalog is not None:
                return self._sample_catalog
            manifest = self.get_manifest()
            eval_lookup: dict[str, dict[str, Any]] = {}
            try:
                report = load_evaluation_report(self.config)
                for row in report.get("samples", []):
                    eval_lookup[row["image_id"]] = row
            except MissingDataError:
                pass

            catalog: list[dict[str, Any]] = []
            for rec in manifest.records:
                eval_row = eval_lookup.get(rec.image_id)
                if eval_row is not None:
                    q_passed = bool(eval_row["quality_passed"])
                    q_score = float(eval_row["quality_score"])
                    cached_score = eval_row.get("research_score")
                    cached_status = eval_row.get("status")
                else:
                    try:
                        img = load_image(rec.image_path, self.config.dataset.supported_extensions)
                        qa = assess_quality(img, self.config.vision)
                        q_passed = qa.passed
                        q_score = round(qa.overall_score, 1)
                    except OpenSightError:
                        q_passed = False
                        q_score = 0.0
                    cached_score = None
                    cached_status = "unable_to_assess" if not q_passed else None

                catalog.append(
                    {
                        "image_id": rec.image_id,
                        "split": rec.split,
                        "raw_grade": rec.raw_grade,
                        "binary_label": rec.binary_label,
                        "label_name": rec.label_name,
                        "label_display": (
                            self.config.dataset.target_label_display
                            if rec.binary_label == 1
                            else self.config.dataset.negative_label_display
                        ),
                        "patient_id": rec.patient_id,
                        "eye_side": rec.eye_side,
                        "is_synthetic": rec.is_synthetic,
                        "synthetic_degradation": rec.synthetic_degradation,
                        "quality_passed": q_passed,
                        "quality_score": q_score,
                        "cached_research_score": cached_score,
                        "cached_status": cached_status,
                        "thumbnail_url": f"/api/samples/{rec.image_id}/thumbnail",
                    }
                )

            self._sample_catalog = catalog
            return catalog

    def get_hero_specimen(self) -> dict[str, Any]:
        """Prepare a crisp, clean fundus sample with OpenCV layers for the interactive lens stage."""
        if self._hero_specimen is not None:
            return self._hero_specimen

        with self._lock:
            if self._hero_specimen is not None:
                return self._hero_specimen
            manifest = self.get_manifest()
            candidates = [
                rec
                for rec in manifest.records
                if rec.synthetic_degradation is None and rec.raw_grade in (3, 2, 4)
            ]
            if not candidates:
                candidates = list(manifest.records)

            chosen = candidates[0]
            for rec in candidates:
                try:
                    img = load_image(rec.image_path, self.config.dataset.supported_extensions)
                    qa = assess_quality(img, self.config.vision)
                    if qa.passed:
                        chosen = rec
                        break
                except OpenSightError:
                    continue

            img = load_image(chosen.image_path, self.config.dataset.supported_extensions)
            qa = assess_quality(img, self.config.vision)
            prep = preprocess_fundus(img, self.config.vision, qa)
            feat_res = extract_fundus_features(prep, self.config.vision)

            self._hero_specimen = {
                "image_id": chosen.image_id,
                "is_synthetic": chosen.is_synthetic,
                "split": chosen.split,
                "raw_grade": chosen.raw_grade,
                "eye_side": chosen.eye_side,
                "quality_score": round(qa.overall_score, 1),
                "laplacian_variance": round(qa.metrics["laplacian_variance"], 1),
                "mean_brightness": round(qa.metrics["mean_brightness"], 1),
                "fov_coverage_pct": round(qa.metrics["fov_area_ratio"] * 100.0, 1),
                "dark_candidates": int(round(feat_res.features["dark_cand_count"])),
                "bright_candidates": int(round(feat_res.features["bright_cand_count"])),
                "layers": {
                    "cropped": encode_image_data_uri(prep.cropped_bgr, max_dim=640, quality=92),
                    "green_clahe": encode_image_data_uri(prep.green_clahe, max_dim=640, quality=92),
                    "normalized": encode_image_data_uri(prep.normalized_bgr, max_dim=640, quality=92),
                    "candidate_overlay": encode_image_data_uri(
                        feat_res.candidate_overlay_bgr, max_dim=640, quality=92
                    ),
                },
            }
            return self._hero_specimen


def create_app(
    config_path: str | Path | None = None,
    bootstrap_demo: bool | None = None,
) -> FastAPI:
    """Instantiate the OpenSight FastAPI research application."""
    config = load_config(config_path)
    do_bootstrap = config.server.auto_bootstrap_demo if bootstrap_demo is None else bootstrap_demo
    state = WorkbenchState(config=config, bootstrap_demo=do_bootstrap)

    app = FastAPI(
        title=f"{config.project.name} Research API",
        version=config.project.version,
        description=config.project.research_notice,
    )
    app.state.opensight = state

    # Structured domain error handlers
    @app.exception_handler(MissingDataError)
    async def handle_missing_data(_req: Request, exc: MissingDataError) -> JSONResponse:
        return JSONResponse(
            status_code=404,
            content={"error_type": "missing_data", "error": str(exc)},
        )

    @app.exception_handler(UnsupportedFileError)
    async def handle_unsupported(_req: Request, exc: UnsupportedFileError) -> JSONResponse:
        return JSONResponse(
            status_code=415,
            content={"error_type": "unsupported_file", "error": str(exc)},
        )

    @app.exception_handler(UnreadableImageError)
    async def handle_unreadable(_req: Request, exc: UnreadableImageError) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content={"error_type": "unreadable_image", "error": str(exc)},
        )

    @app.exception_handler(ModelNotTrainedError)
    async def handle_untrained(_req: Request, exc: ModelNotTrainedError) -> JSONResponse:
        return JSONResponse(
            status_code=503,
            content={"error_type": "model_not_trained", "error": str(exc)},
        )

    @app.exception_handler(ConfigurationError)
    async def handle_config_err(_req: Request, exc: ConfigurationError) -> JSONResponse:
        return JSONResponse(
            status_code=500,
            content={"error_type": "configuration_error", "error": str(exc)},
        )

    if STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    def serve_index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/status")
    def api_status() -> dict[str, Any]:
        manifest = state.get_manifest()
        model_ready = config.artifacts.model_path.is_file() and config.artifacts.metadata_path.is_file()
        model_meta = state.get_model().metadata if model_ready else None
        eval_ready = config.artifacts.evaluation_path.is_file()
        catalog = state.get_sample_catalog()
        quality_pass_count = sum(1 for item in catalog if item["quality_passed"])
        quality_fail_count = len(catalog) - quality_pass_count

        return {
            "project": {
                "name": config.project.name,
                "version": config.project.version,
                "research_notice": config.project.research_notice,
            },
            "dataset": {
                "mode": manifest.mode,
                "display_name": manifest.display_name,
                "is_synthetic": manifest.is_synthetic,
                "total_images": len(manifest.records),
                "quality_passed_images": quality_pass_count,
                "quality_failed_images": quality_fail_count,
                "target_label_name": config.dataset.target_label_name,
                "target_label_display": config.dataset.target_label_display,
                "negative_label_display": config.dataset.negative_label_display,
                "label_mapping": {
                    "negative_grades": list(config.dataset.negative_grades),
                    "positive_grades": list(config.dataset.positive_grades),
                },
            },
            "splits": manifest.split_summary.to_dict() if manifest.split_summary else None,
            "quality_thresholds": {
                "min_laplacian_var": config.vision.quality.min_laplacian_var,
                "min_brightness": config.vision.quality.min_brightness,
                "max_brightness": config.vision.quality.max_brightness,
                "min_fov_area_ratio": config.vision.quality.min_fov_area_ratio,
                "min_circularity": config.vision.quality.min_circularity,
                "max_center_offset_ratio": config.vision.quality.max_center_offset_ratio,
            },
            "modeling": {
                "ready": model_ready,
                "evaluation_ready": eval_ready,
                "algorithm": config.modeling.algorithm,
                "decision_threshold": config.modeling.decision_threshold,
                "uncertainty_low": config.modeling.uncertainty_low,
                "uncertainty_high": config.modeling.uncertainty_high,
                "trained_at_utc": model_meta.get("trained_at_utc") if model_meta else None,
            },
        }

    @app.get("/api/hero-specimen")
    def api_hero_specimen() -> dict[str, Any]:
        return state.get_hero_specimen()

    @app.get("/api/samples")
    def api_samples(
        split: str | None = Query(default=None),
        label: int | None = Query(default=None),
        quality: str | None = Query(default=None, description="passed | failed"),
        search: str | None = Query(default=None),
    ) -> dict[str, Any]:
        catalog = state.get_sample_catalog()
        filtered = catalog

        if split and split != "all":
            filtered = [item for item in filtered if item["split"] == split]
        if label is not None:
            filtered = [item for item in filtered if item["binary_label"] == label]
        if quality == "passed":
            filtered = [item for item in filtered if item["quality_passed"]]
        elif quality == "failed":
            filtered = [item for item in filtered if not item["quality_passed"]]
        if search:
            q = search.strip().lower()
            filtered = [
                item
                for item in filtered
                if q in item["image_id"].lower()
                or (item["patient_id"] and q in item["patient_id"].lower())
                or (item["synthetic_degradation"] and q in item["synthetic_degradation"].lower())
            ]

        return {
            "total": len(catalog),
            "filtered_count": len(filtered),
            "dataset_is_synthetic": config.dataset.is_synthetic,
            "samples": filtered,
        }

    @app.get("/api/samples/{image_id}/thumbnail")
    def api_sample_thumbnail(image_id: str) -> Response:
        rec = state.get_record(image_id)
        img = load_image(rec.image_path, config.dataset.supported_extensions)
        thumb = cv2.resize(img, (160, 160), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", thumb, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
        if not ok:
            raise UnreadableImageError(f"Could not encode thumbnail for '{image_id}'.")
        return Response(
            content=buf.tobytes(),
            media_type="image/jpeg",
            headers={"Cache-Control": "public, max-age=3600"},
        )

    @app.get("/api/analyze/{image_id}")
    def api_analyze(image_id: str) -> dict[str, Any]:
        rec = state.get_record(image_id)
        loaded_model = state.get_model()
        return analyze_image_path(
            rec.image_path,
            config=config,
            loaded_model=loaded_model,
            record=rec,
            include_stage_images=True,
        )

    @app.get("/api/evaluation")
    def api_evaluation() -> dict[str, Any]:
        return load_evaluation_report(config)

    @app.post("/api/evaluation/simulate")
    def api_evaluation_simulate(payload: SimulateThresholdRequest) -> dict[str, Any]:
        if payload.uncertainty_low > payload.uncertainty_high:
            raise HTTPException(
                status_code=422,
                detail="uncertainty_low must be less than or equal to uncertainty_high.",
            )
        report = load_evaluation_report(config)
        return simulate_operating_point(
            report,
            decision_threshold=payload.decision_threshold,
            uncertainty_low=payload.uncertainty_low,
            uncertainty_high=payload.uncertainty_high,
        )

    @app.get("/api/export/evaluation.json")
    def api_export_evaluation_json() -> Response:
        report = load_evaluation_report(config)
        body = json.dumps(report, indent=2)
        return Response(
            content=body,
            media_type="application/json",
            headers={
                "Content-Disposition": 'attachment; filename="opensight_evaluation_audit.json"'
            },
        )

    @app.get("/api/export/evaluation.csv")
    def api_export_evaluation_csv(
        threshold: float | None = Query(default=None, ge=0.0, le=1.0),
        uncertainty_low: float | None = Query(default=None, ge=0.0, le=1.0),
        uncertainty_high: float | None = Query(default=None, ge=0.0, le=1.0),
    ) -> Response:
        report = load_evaluation_report(config)
        pol = report["decision_policy"]
        thr = pol["decision_threshold"] if threshold is None else threshold
        u_lo = pol["uncertainty_low"] if uncertainty_low is None else uncertainty_low
        u_hi = pol["uncertainty_high"] if uncertainty_high is None else uncertainty_high
        if u_lo > u_hi:
            raise HTTPException(
                status_code=422,
                detail="uncertainty_low must be less than or equal to uncertainty_high.",
            )

        sim = simulate_operating_point(report, thr, u_lo, u_hi)
        buf = io.StringIO()
        buf.write("# OpenSight Research Audit Export (NOT A CLINICAL OR DIAGNOSTIC REPORT)\n")
        buf.write(
            f"# Dataset: {report['dataset']['display_name']} (synthetic={report['dataset']['is_synthetic']})\n"
        )
        buf.write(
            f"# Operating Policy: threshold={thr:.2f}, uncertainty_band=[{u_lo:.2f}, {u_hi:.2f}]\n"
        )
        buf.write(f"# Notice: {report['clinical_limitation_notice']}\n")

        fieldnames = [
            "image_id",
            "patient_id",
            "raw_grade",
            "true_binary",
            "quality_passed",
            "quality_score",
            "research_score",
            "status",
            "deferral_reason",
            "predicted_binary",
        ]
        writer = csv.DictWriter(buf, fieldnames=fieldnames)
        writer.writeheader()
        for row in sim["samples"]:
            writer.writerow({k: row.get(k, "") for k in fieldnames})

        return Response(
            content=buf.getvalue(),
            media_type="text/csv; charset=utf-8",
            headers={
                "Content-Disposition": 'attachment; filename="opensight_evaluation_audit.csv"'
            },
        )

    @app.get("/api/export/sample/{image_id}.json")
    def api_export_sample_json(image_id: str) -> Response:
        rec = state.get_record(image_id)
        loaded_model = state.get_model()
        analysis = analyze_image_path(
            rec.image_path,
            config=config,
            loaded_model=loaded_model,
            record=rec,
            include_stage_images=False,
        )
        safe_id = _safe_filename_part(image_id)
        return Response(
            content=json.dumps(analysis, indent=2),
            media_type="application/json",
            headers={
                "Content-Disposition": f'attachment; filename="opensight_sample_{safe_id}.json"'
            },
        )

    return app

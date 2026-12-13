"""Integration tests for OpenSight's FastAPI local research workbench."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from opensight.config import AppConfig
from opensight.web import create_app


def test_fastapi_endpoints_end_to_end(
    test_config_path: Path,
    trained_test_config: AppConfig,
) -> None:
    assert trained_test_config.artifacts.model_path.is_file()
    app = create_app(config_path=test_config_path, bootstrap_demo=False)
    client = TestClient(app)

    # Landing page HTML
    root = client.get("/")
    assert root.status_code == 200
    assert "OpenSight" in root.text
    assert "Not a diagnostic tool" in root.text

    # System status
    status = client.get("/api/status")
    assert status.status_code == 200
    s_data = status.json()
    assert s_data["dataset"]["is_synthetic"] is True
    assert s_data["splits"]["patient_overlap_count"] == 0
    assert s_data["modeling"]["ready"] is True

    # Hero optical specimen
    hero = client.get("/api/hero-specimen")
    assert hero.status_code == 200
    h_data = hero.json()
    assert set(h_data["layers"].keys()) == {"cropped", "green_clahe", "normalized", "candidate_overlay"}

    # Samples list + filters
    samples = client.get("/api/samples", params={"quality": "failed"})
    assert samples.status_code == 200
    failed_list = samples.json()["samples"]
    assert len(failed_list) >= 1
    assert all(not item["quality_passed"] for item in failed_list)

    # Thumbnail & live OpenCV analysis on a quality-failed sample
    target_id = failed_list[0]["image_id"]
    thumb = client.get(f"/api/samples/{target_id}/thumbnail")
    assert thumb.status_code == 200
    assert thumb.headers["content-type"].startswith("image/jpeg")

    analysis = client.get(f"/api/analyze/{target_id}")
    assert analysis.status_code == 200
    a_data = analysis.json()
    assert a_data["status"] == "unable_to_assess"
    assert a_data["deferral_reason"] == "quality_gate_failed"
    assert len(a_data["stages"]) == 6

    # Missing image ID returns structured 404 error
    missing = client.get("/api/analyze/nonexistent_sample_id")
    assert missing.status_code == 404
    assert missing.json()["error_type"] == "missing_data"

    # Evaluation report endpoint
    ev = client.get("/api/evaluation")
    assert ev.status_code == 200
    e_data = ev.json()
    assert "confusion_matrix" in e_data["assessed_metrics"]
    assert "do not establish clinical performance" in e_data["clinical_limitation_notice"].lower()

    # Interactive operating-point simulation endpoint
    sim = client.post(
        "/api/evaluation/simulate",
        json={"decision_threshold": 0.60, "uncertainty_low": 0.45, "uncertainty_high": 0.75},
    )
    assert sim.status_code == 200
    sim_data = sim.json()
    assert sim_data["decision_policy"]["decision_threshold"] == 0.6
    assert "operating_point" in sim_data

    # Reject invalid uncertainty bounds
    bad_sim = client.post(
        "/api/evaluation/simulate",
        json={"decision_threshold": 0.50, "uncertainty_low": 0.80, "uncertainty_high": 0.20},
    )
    assert bad_sim.status_code == 422

    # Research audit exports (CSV & JSON)
    exp_csv = client.get(
        "/api/export/evaluation.csv",
        params={"threshold": 0.5, "uncertainty_low": 0.35, "uncertainty_high": 0.65},
    )
    assert exp_csv.status_code == 200
    assert "NOT A CLINICAL OR DIAGNOSTIC REPORT" in exp_csv.text
    assert "image_id,patient_id" in exp_csv.text

    exp_json = client.get("/api/export/evaluation.json")
    assert exp_json.status_code == 200
    assert "attachment" in exp_json.headers.get("content-disposition", "")

    exp_sample = client.get(f"/api/export/sample/{target_id}.json")
    assert exp_sample.status_code == 200
    assert exp_sample.json()["status"] == "unable_to_assess"
    assert exp_sample.json()["stages"] == []

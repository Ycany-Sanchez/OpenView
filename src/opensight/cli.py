"""Command-line interface for OpenSight research pipeline and local workbench."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import uvicorn

from opensight.config import AppConfig, load_config
from opensight.data import generate_synthetic_dataset
from opensight.evaluation import evaluate_model
from opensight.exceptions import OpenSightError
from opensight.modeling import compare_algorithms, train_model


def _ensure_demo_if_configured(config: AppConfig, overwrite: bool = False) -> None:
    if config.dataset.is_synthetic:
        res = generate_synthetic_dataset(config, overwrite=overwrite)
        print(f"[data] {res['message']}")


def cmd_generate_demo(config: AppConfig, overwrite: bool = False) -> int:
    res = generate_synthetic_dataset(config, overwrite=overwrite)
    print(res["message"])
    if res.get("degradation_counts"):
        print(f"Degradation breakdown: {res['degradation_counts']}")
    print(f"Labels CSV: {res['labels_csv']}")
    print(f"Images dir: {res['images_dir']}")
    return 0


def cmd_train(config: AppConfig) -> int:
    meta = train_model(config)
    split_info = meta["splits"]
    q_info = meta["quality_gate_summary"]
    print(f"[train] Trained {meta['modeling']['algorithm']} for '{meta['dataset']['target_label_name']}'.")
    print(
        f"[train] Dataset: {meta['dataset']['display_name']} "
        f"(synthetic={meta['dataset']['is_synthetic']})"
    )
    print(
        f"[train] Split strategy: {split_info['strategy']} "
        f"(patient_grouping={split_info['patient_grouping_used']}, "
        f"patient_overlap={split_info['patient_overlap_count']})"
    )
    if split_info.get("warning"):
        print(f"[train] Warning: {split_info['warning']}")
    print(
        f"[train] Training quality gate: {q_info['train_quality_passed']}/{q_info['train_total']} passed "
        f"({q_info['train_quality_rejected']} rejected as unsuitable)."
    )
    print(f"[train] Saved model to {config.artifacts.model_path}")
    print(f"[notice] {config.project.research_notice}")
    return 0


def cmd_evaluate(config: AppConfig, split_name: str = "test") -> int:
    report = evaluate_model(config, split_name=split_name)
    d = report["deferral_summary"]
    am = report["assessed_metrics"]
    qp = report["all_quality_passing_metrics"]

    print(f"[eval] Split '{split_name}' ({d['total_samples']} total images)")
    print(
        f"[eval] Deferrals: {d['quality_rejected']} failed quality gate, "
        f"{d['uncertain_deferred']} in uncertainty band, {d['assessed_count']} assessed "
        f"(coverage {d['coverage_rate'] * 100:.1f}%)."
    )
    print(
        f"[eval] Assessed subset (n={am['n_samples']}): "
        f"Sensitivity={am['sensitivity']}, Specificity={am['specificity']}, "
        f"ROC-AUC={am['roc_auc']}, CM={am['confusion_matrix']}"
    )
    print(
        f"[eval] All quality-passing (n={qp['n_samples']}): "
        f"Sensitivity={qp['sensitivity']}, Specificity={qp['specificity']}, "
        f"ROC-AUC={qp['roc_auc']}, CM={qp['confusion_matrix']}"
    )
    print(f"[eval] Report saved to {config.artifacts.evaluation_path}")
    print(f"[disclaimer] {report['clinical_limitation_notice']}")
    return 0


def cmd_compare_models(config: AppConfig) -> int:
    rows = compare_algorithms(config)
    print(f"[compare] Benchmarking CPU classifiers on '{config.dataset.display_name}' (patient-grouped split):")
    print(
        f"{'Algorithm':<24} {'Assessed':>8} {'Coverage':>9} {'Sens':>8} {'Spec':>8} {'AUC(Assessed)':>14} {'AUC(AllQP)':>11}"
    )
    print("-" * 88)
    for r in rows:
        fmt = lambda v: "N/A" if v is None else f"{v:.3f}"
        print(
            f"{r['algorithm']:<24} {r['assessed_count']:>8d} {r['coverage_rate'] * 100:>8.1f}% "
            f"{fmt(r['assessed_sensitivity']):>8} {fmt(r['assessed_specificity']):>8} "
            f"{fmt(r['assessed_roc_auc']):>14} {fmt(r['all_qp_roc_auc']):>11}"
        )
    print(f"[notice] {config.project.research_notice}")
    return 0


def cmd_pipeline(config: AppConfig, overwrite: bool = False) -> int:
    _ensure_demo_if_configured(config, overwrite=overwrite)
    cmd_train(config)
    cmd_evaluate(config, split_name="test")
    return 0


def cmd_serve(
    config: AppConfig,
    host: str | None = None,
    port: int | None = None,
    no_bootstrap: bool = False,
) -> int:
    from opensight.web.app import create_app

    app = create_app(config_path=config.config_path, bootstrap_demo=not no_bootstrap)
    bind_host = host or config.server.host
    bind_port = port or config.server.port
    print(f"[serve] Starting OpenSight local research workbench at http://{bind_host}:{bind_port}")
    print(f"[notice] {config.project.research_notice}")
    uvicorn.run(app, host=bind_host, port=bind_port, log_level="info")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="opensight",
        description="OpenSight — Educational research prototype for retinal fundus image screening.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to YAML configuration file (defaults to OPENSIGHT_CONFIG or config/default.yaml).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("generate-demo", help="Generate the clearly labeled synthetic demo dataset.")
    p_demo.add_argument("--overwrite", action="store_true", help="Regenerate synthetic demo images.")

    sub.add_parser("train", help="Run patient-grouped splitting, quality gating, and model training.")

    p_eval = sub.add_parser("evaluate", help="Evaluate trained model on a dataset split.")
    p_eval.add_argument("--split", default="test", choices=["train", "val", "test"])

    sub.add_parser(
        "compare-models",
        help="Benchmark all configured CPU scikit-learn algorithms on the same patient-grouped split.",
    )

    p_pipe = sub.add_parser("pipeline", help="Generate demo (if synthetic), train, and evaluate.")
    p_pipe.add_argument("--overwrite", action="store_true", help="Regenerate synthetic demo if present.")

    p_serve = sub.add_parser("serve", help="Launch the local FastAPI web workbench.")
    p_serve.add_argument("--host", default=None, help="Bind host (overrides config).")
    p_serve.add_argument("--port", type=int, default=None, help="Bind port (overrides config).")
    p_serve.add_argument(
        "--no-bootstrap",
        action="store_true",
        help="Disable automatic synthetic demo setup when starting the server.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config)
        if args.command == "generate-demo":
            return cmd_generate_demo(config, overwrite=args.overwrite)
        if args.command == "train":
            return cmd_train(config)
        if args.command == "evaluate":
            return cmd_evaluate(config, split_name=args.split)
        if args.command == "compare-models":
            return cmd_compare_models(config)
        if args.command == "pipeline":
            return cmd_pipeline(config, overwrite=args.overwrite)
        if args.command == "serve":
            return cmd_serve(config, host=args.host, port=args.port, no_bootstrap=args.no_bootstrap)
        parser.error(f"Unknown command: {args.command}")
    except OpenSightError as exc:
        print(f"OpenSight error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

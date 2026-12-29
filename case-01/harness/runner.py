"""Harness Runner — 1-command pipeline: Load -> Train -> Export ONNX -> Eval -> Keep/Discard."""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path
from typing import Any

import yaml

from core.contract import BaseTask
from core.gate import ModelRegistry
from tasks.router_intent.task import RouterIntentTask

TASK_REGISTRY: dict[str, type[BaseTask]] = {
    "router_intent": RouterIntentTask,
    # Sau này cắm thêm:
    # "semantic_eot": SemanticEotTask,
    # "overlap_conf": OverlapConfTask,
}


def run_harness_from_config(
    config: dict[str, Any], verbose: bool = True
) -> dict[str, Any]:
    harness_root = Path(__file__).resolve().parent
    task_name = config["task"]
    if task_name not in TASK_REGISTRY:
        raise ValueError(
            f"Unknown task '{task_name}'. Available: {list(TASK_REGISTRY.keys())}"
        )

    data_dir = harness_root / config["data_dir"]
    task = TASK_REGISTRY[task_name](config=config, data_dir=data_dir)

    datasets = task.load_data()
    task.train(datasets)

    with tempfile.TemporaryDirectory() as tmpdir:
        candidate_onnx = Path(tmpdir) / f"{task_name}_candidate.onnx"
        task.export_onnx(candidate_onnx)
        size_kb = candidate_onnx.stat().st_size / 1024.0

        val_metrics = task.evaluate_onnx(
            candidate_onnx, datasets, split="val", include_errors=True
        )
        test_metrics = task.evaluate_onnx(
            candidate_onnx, datasets, split="golden_test", include_errors=False
        )

        registry = ModelRegistry(harness_root / "registry")
        decision = registry.evaluate_gate(
            task_name=task_name,
            candidate_onnx=candidate_onnx,
            test_metrics=test_metrics,
            val_metrics=val_metrics,
            config=config,
        )

    if verbose:
        print(f"=== [HARNESS RUNNER] Task: {task_name} ({config['model'].get('type')}) ===")
        print(
            f"[1/4] Loaded data | train={len(datasets['train'][0])} "
            f"| val={len(datasets['val'][0])} "
            f"| golden_test={len(datasets['golden_test'][0])} (LOCKED)"
        )
        print("[2/4] Model trained on train split.")
        print(f"[3/4] Exported ONNX: {candidate_onnx.name} ({size_kb:.1f} KB)")
        print("\n=== [4/4] INDEPENDENT EVALUATION & KEEP/DISCARD GATE ===")
        print(
            f"  Val         | Macro-F1={val_metrics.metrics['macro_f1']:.4f} "
            f"| Acc={val_metrics.metrics['accuracy']:.4f} "
            f"| Errors={len(val_metrics.val_error_samples)}"
        )
        print(
            f"  Golden Test | Macro-F1={test_metrics.metrics['macro_f1']:.4f} "
            f"| Acc={test_metrics.metrics['accuracy']:.4f} "
            f"| p95 Latency={test_metrics.p95_latency_ms:.3f} ms"
        )
        print(f"  Decision    | {decision.decision} (SLA Passed: {decision.sla_passed})")
        print(f"  Reason      | {decision.reason}")
        if decision.registry_version:
            print(
                f"  Saved       | registry/{task_name}/best_model.onnx "
                f"(version: {decision.registry_version})"
            )

    return {
        "task_name": task_name,
        "size_kb": round(size_kb, 1),
        "val_metrics": val_metrics.to_dict(),
        "test_metrics": test_metrics.to_dict(),
        "decision": decision.to_dict(),
    }


def run_harness(config_path: Path, verbose: bool = True) -> dict[str, Any]:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    return run_harness_from_config(config, verbose=verbose)


def main() -> None:
    parser = argparse.ArgumentParser(description="Case-01 ML Harness Runner")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/router_intent.yaml"),
        help="Path to YAML config file",
    )
    args = parser.parse_args()
    cfg = args.config
    if not cfg.is_absolute():
        cfg = Path(__file__).resolve().parent / cfg
    run_harness(cfg, verbose=True)


if __name__ == "__main__":
    main()

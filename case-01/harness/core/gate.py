"""Keep / Discard Gate & Versioned Model Registry."""

from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from core.schema import EvalMetrics, GateDecision


class ModelRegistry:
    def __init__(self, registry_root: Path) -> None:
        self.registry_root = registry_root
        self.registry_root.mkdir(parents=True, exist_ok=True)

    def _task_dir(self, task_name: str) -> Path:
        d = self.registry_root / task_name
        d.mkdir(parents=True, exist_ok=True)
        return d

    def get_baseline(self, task_name: str) -> dict[str, Any] | None:
        meta_path = self._task_dir(task_name) / "best_meta.json"
        if not meta_path.exists():
            return None
        return json.loads(meta_path.read_text(encoding="utf-8"))

    def evaluate_gate(
        self,
        task_name: str,
        candidate_onnx: Path,
        test_metrics: EvalMetrics,
        val_metrics: EvalMetrics,
        config: dict[str, Any],
    ) -> GateDecision:
        sla = config.get("sla", {})
        min_primary = float(sla.get("min_primary_metric", 0.0))
        max_p95_ms = float(sla.get("max_p95_latency_ms", 9999.0))

        sla_passed = (
            test_metrics.primary_metric_value >= min_primary
            and test_metrics.p95_latency_ms <= max_p95_ms
        )

        baseline = self.get_baseline(task_name)
        baseline_score = (
            float(baseline["golden_test"]["primary_metric_value"])
            if baseline is not None
            else None
        )
        candidate_score = test_metrics.primary_metric_value

        improved = (baseline_score is None) or (candidate_score > baseline_score + 1e-6)

        task_dir = self._task_dir(task_name)
        run_id = datetime.now(timezone.utc).strftime("v%Y%m%d_%H%M%S")

        if improved:
            version_dir = task_dir / "versions" / run_id
            version_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(candidate_onnx, version_dir / "model.onnx")
            shutil.copy2(candidate_onnx, task_dir / "best_model.onnx")

            meta = {
                "version": run_id,
                "task_name": task_name,
                "sla_passed": sla_passed,
                "config": config,
                "golden_test": test_metrics.to_dict(),
                "val": {
                    k: v
                    for k, v in val_metrics.to_dict().items()
                    if k != "val_error_samples"
                },
            }
            (version_dir / "meta.json").write_text(
                json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            (task_dir / "best_meta.json").write_text(
                json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            decision = GateDecision(
                decision="KEEP",
                reason=(
                    f"Vượt baseline ({baseline_score} -> {candidate_score:.4f}); "
                    f"SLA={'PASS' if sla_passed else 'CHƯA ĐẠT (lưu làm baseline tạm)'}"
                ),
                sla_passed=sla_passed,
                improved_over_baseline=True,
                baseline_score=baseline_score,
                candidate_score=candidate_score,
                registry_version=run_id,
            )
        else:
            decision = GateDecision(
                decision="DISCARD",
                reason=(
                    f"Không vượt baseline hiện tại ({candidate_score:.4f} <= {baseline_score:.4f}). "
                    f"Giữ nguyên bản cũ và gửi lỗi tập Val cho Commander phân tích."
                ),
                sla_passed=sla_passed,
                improved_over_baseline=False,
                baseline_score=baseline_score,
                candidate_score=candidate_score,
                registry_version=None,
            )

        # Always save Val error report (never Golden Test samples!) for Commander error analysis
        commander_report = {
            "run_id": run_id,
            "decision": decision.to_dict(),
            "val_metrics": val_metrics.to_dict(),
            "golden_test_summary": {
                "primary_metric": test_metrics.primary_metric_name,
                "score": test_metrics.primary_metric_value,
                "p95_latency_ms": test_metrics.p95_latency_ms,
                "metrics": test_metrics.metrics,
            },
        }
        (task_dir / "last_commander_report.json").write_text(
            json.dumps(commander_report, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        # Append to audit history
        with (task_dir / "history.jsonl").open("a", encoding="utf-8") as f:
            f.write(
                json.dumps(
                    {
                        "run_id": run_id,
                        "decision": decision.decision,
                        "sla_passed": sla_passed,
                        "golden_score": candidate_score,
                        "p95_latency_ms": test_metrics.p95_latency_ms,
                        "model_params": config.get("model", {}),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

        return decision

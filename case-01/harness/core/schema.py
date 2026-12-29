"""Shared schemas for the Case-01 ML Training & Evaluation Harness."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class EvalMetrics:
    task_name: str
    split: str  # "val" or "golden_test"
    primary_metric_name: str
    primary_metric_value: float
    metrics: dict[str, float]
    p95_latency_ms: float
    num_samples: int
    # Only populated for "val" split — NEVER exposed from "golden_test" to Commander
    val_error_samples: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class GateDecision:
    decision: str  # "KEEP" | "DISCARD"
    reason: str
    sla_passed: bool
    improved_over_baseline: bool
    baseline_score: float | None
    candidate_score: float
    registry_version: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

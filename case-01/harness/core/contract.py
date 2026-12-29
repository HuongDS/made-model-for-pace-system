"""Unified Task Contract — every small model worker implements this interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from core.schema import EvalMetrics


class BaseTask(ABC):
    """Standard 4-method contract matching Training-Harness-Architecture.drawio."""

    task_name: str = ""
    primary_metric: str = "macro_f1"

    def __init__(self, config: dict[str, Any], data_dir: Path) -> None:
        self.config = config
        self.data_dir = data_dir
        self.model: Any = None

    @abstractmethod
    def load_data(self) -> dict[str, Any]:
        """Load train, val, and locked golden_test datasets."""

    @abstractmethod
    def train(self, datasets: dict[str, Any]) -> Any:
        """Train candidate model strictly on train split."""

    @abstractmethod
    def export_onnx(self, output_path: Path) -> Path:
        """Export trained candidate model to ONNX for fast CPU runtime."""

    @abstractmethod
    def evaluate_onnx(
        self,
        onnx_path: Path,
        datasets: dict[str, Any],
        split: str,
        include_errors: bool = False,
    ) -> EvalMetrics:
        """Evaluate exported ONNX model on 'val' or 'golden_test'."""

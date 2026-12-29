"""Worker 1: router_intent_model (TF-IDF + LogisticRegression -> ONNX CPU)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import StringTensorType
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline

from core.contract import BaseTask
from core.schema import EvalMetrics
from tasks.router_intent.adapter import RouterIntentAdapter, normalize_text


def _load_jsonl(path: Path) -> tuple[list[str], list[str]]:
    texts, labels = [], []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            texts.append(normalize_text(row["text"]))
            labels.append(row["label"])
    return texts, labels


class RouterIntentTask(BaseTask):
    task_name = "router_intent"
    primary_metric = "macro_f1"

    def load_data(self) -> dict[str, Any]:
        return {
            "train": _load_jsonl(self.data_dir / "train.jsonl"),
            "val": _load_jsonl(self.data_dir / "val.jsonl"),
            "golden_test": _load_jsonl(self.data_dir / "golden_test.jsonl"),
        }

    def train(self, datasets: dict[str, Any]) -> Pipeline:
        mcfg = self.config.get("model", {})
        x_train, y_train = datasets["train"]

        pipeline = Pipeline(
            [
                (
                    "tfidf",
                    TfidfVectorizer(
                        lowercase=False,
                        token_pattern=r"\S+",
                        ngram_range=(
                            int(mcfg.get("ngram_min", 1)),
                            int(mcfg.get("ngram_max", 2)),
                        ),
                        max_features=int(mcfg.get("max_features", 3000)),
                        sublinear_tf=bool(mcfg.get("sublinear_tf", True)),
                    ),
                ),
                (
                    "clf",
                    LogisticRegression(
                        C=float(mcfg.get("C", 3.0)),
                        class_weight=mcfg.get("class_weight", "balanced"),
                        max_iter=int(mcfg.get("max_iter", 1000)),
                        random_state=42,
                    ),
                ),
            ]
        )
        pipeline.fit(x_train, y_train)
        self.model = pipeline
        return pipeline

    def export_onnx(self, output_path: Path) -> Path:
        if self.model is None:
            raise RuntimeError("Model must be trained before exporting to ONNX.")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        clf = self.model.named_steps["clf"]
        tfidf = self.model.named_steps["tfidf"]
        onnx_model = convert_sklearn(
            self.model,
            initial_types=[("text_input", StringTensorType([None, 1]))],
            options={
                id(clf): {"zipmap": False},
                id(tfidf): {"separators": [" "]},
            },
            target_opset=15,
        )
        output_path.write_bytes(onnx_model.SerializeToString())
        return output_path

    def evaluate_onnx(
        self,
        onnx_path: Path,
        datasets: dict[str, Any],
        split: str,
        include_errors: bool = False,
    ) -> EvalMetrics:
        x_eval, y_true = datasets[split]
        adapter = RouterIntentAdapter(onnx_path)

        # Warm-up 5 runs for accurate p95 latency measurement
        for sample in x_eval[:5]:
            adapter.predict(sample)

        y_pred: list[str] = []
        latencies_ms: list[float] = []
        errors: list[dict[str, Any]] = []

        for text, true_label in zip(x_eval, y_true):
            t0 = time.perf_counter()
            res = adapter.predict(text)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            pred_label = res["intent"]
            y_pred.append(pred_label)
            if include_errors and pred_label != true_label:
                errors.append(
                    {
                        "text": text,
                        "true_label": true_label,
                        "pred_label": pred_label,
                        "confidence": res["confidence"],
                    }
                )

        macro_f1 = float(f1_score(y_true, y_pred, average="macro"))
        accuracy = float(accuracy_score(y_true, y_pred))
        p95_ms = float(np.percentile(latencies_ms, 95))

        return EvalMetrics(
            task_name=self.task_name,
            split=split,
            primary_metric_name=self.primary_metric,
            primary_metric_value=round(macro_f1, 4),
            metrics={
                "macro_f1": round(macro_f1, 4),
                "accuracy": round(accuracy, 4),
            },
            p95_latency_ms=round(p95_ms, 3),
            num_samples=len(y_true),
            val_error_samples=errors[:30] if include_errors else [],
        )

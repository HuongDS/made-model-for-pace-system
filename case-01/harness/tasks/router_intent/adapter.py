"""Runtime ONNX adapter for router_intent_model — ready to plug into Case-01."""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort

_PUNCT_RE = re.compile(r"[,.\?!;:\-\(\)\[\]\"'`/]+")
_SPACE_RE = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    """Shared UTF-8 safe normalization so sklearn and ONNX tokenize identically."""
    cleaned = _PUNCT_RE.sub(" ", text.strip().lower())
    return _SPACE_RE.sub(" ", cleaned).strip()


class RouterIntentAdapter:
    """Fast CPU inference wrapper (<2ms) matching Case-01 Turn & Floor Router."""

    def __init__(self, onnx_path: str | Path) -> None:
        self.onnx_path = Path(onnx_path)
        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = 2
        self.session = ort.InferenceSession(
            str(self.onnx_path),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name

    def predict(self, text: str) -> dict[str, Any]:
        t0 = time.perf_counter()
        normalized = normalize_text(text)
        inp = np.array([[normalized]], dtype=object)
        labels, probs = self.session.run(None, {self.input_name: inp})
        latency_ms = (time.perf_counter() - t0) * 1000.0

        intent = str(labels[0])
        confidence = float(np.max(probs[0]))
        return {
            "intent": intent,
            "confidence": round(confidence, 4),
            "latency_ms": round(latency_ms, 3),
        }


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    model_path = root / "registry" / "router_intent" / "best_model.onnx"
    adapter = RouterIntentAdapter(model_path)
    samples = [
        "dạ theo em JWT gồm Header Payload và Signature để xác thực stateless ạ",
        "thầy đọc lại đề giúp em với loa vừa bị rè",
        "ý thầy là câu này cần lấy ví dụ thực tế hay chỉ nêu lý thuyết thôi ạ",
        "câu này nhóm em chưa ôn kịp cho tụi em skip sang câu sau nhé thầy",
        "ê mày chỉnh lại cái mic gần giữa bàn chút coi",
    ]
    print("=== LIVE ONNX ADAPTER TEST (CPU) ===")
    for s in samples:
        res = adapter.predict(s)
        print(
            f"[{res['intent']:9s} | conf={res['confidence']:.3f} | "
            f"{res['latency_ms']:.2f}ms] {s}"
        )

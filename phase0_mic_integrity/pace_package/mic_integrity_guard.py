"""Self-contained Drop-in Mic Integrity Guard (v3 Gain-Invariant) for WhisperLiveKit-PACE.

Copy this file alongside `mic_integrity.onnx` into `whisperlivekit/pace/`.
Dependencies: ONLY `numpy` and `onnxruntime` (both already present in WhisperLiveKit-PACE).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import onnxruntime as ort

LABELS: List[str] = [
    "OWNER_OK",         # 0: Đúng chủ máy nói bình thường
    "PEER_BLEED",       # 1: Lọt giọng SV khác trong phòng -> cảnh báo ngồi quá gần
    "UNKNOWN_VOICE",    # 2: Giọng lạ không thuộc phòng thi -> cảnh báo bất thường/gian lận
    "NOISE_UNCERTAIN",  # 3: Nhiễu nền / tạp âm / tín hiệu chưa đủ tin cậy -> bỏ qua
]
ID_TO_LABEL: Dict[int, str] = {idx: label for idx, label in enumerate(LABELS)}

# 12 Gain-Invariant features expected by `mic_integrity.onnx` (v3)
FEATURE_NAMES: List[str] = [
    "sim_owner",
    "max_sim_peer",
    "second_sim_peer",
    "margin_owner_peer",
    "sim_peer_gap",
    "enroll_sim_owner_peer",
    "self_snr_db",
    "speech_activity_ratio",
    "zero_crossing_rate",
    "energy_ratio_self_peer_db",
    "peer_vad_active_count",
    "matched_vs_max_peer_diff_db",
]

ALERT_MAP = {
    "OWNER_OK": ("NONE", "Đúng giọng chủ máy."),
    "PEER_BLEED": (
        "WARNING_PROXIMITY",
        "Cảnh báo: Phát hiện lọt giọng từ sinh viên khác — các sinh viên đang ngồi quá gần nhau.",
    ),
    "UNKNOWN_VOICE": (
        "ALERT_UNKNOWN_SPEAKER",
        "Cảnh báo: Phát hiện giọng nói lạ không thuộc danh sách phòng thi xuất hiện vào mic.",
    ),
    "NOISE_UNCERTAIN": ("NONE", "Nhiễu nền hoặc tín hiệu quá ngắn — bỏ qua."),
}


@dataclass
class MicWindowFeatures:
    """1.5s window features for one student mic (compatible with PACE voiceprint.py)."""

    sim_owner: float
    max_sim_peer: float
    second_sim_peer: float
    margin_owner_peer: float
    sim_peer_gap: float
    enroll_sim_owner_peer: float
    self_snr_db: float
    speech_activity_ratio: float
    zero_crossing_rate: float
    energy_ratio_self_peer_db: float
    peer_vad_active_count: float
    matched_vs_max_peer_diff_db: float

    def to_vector(self) -> List[float]:
        return [float(getattr(self, name)) for name in FEATURE_NAMES]


@dataclass
class MicGuardDecision:
    label: str
    confidence: float
    alert_type: str
    debounced_alert_type: str
    message: str
    probabilities: Dict[str, float]


class MicIntegrityGuard:
    """CPU ONNX Runtime guard with built-in per-student 2-window production debounce."""

    def __init__(
        self,
        onnx_path: Optional[str | Path] = None,
        debounce_windows: int = 2,
        min_alert_confidence: float = 0.60,
    ) -> None:
        if onnx_path is None:
            onnx_path = Path(__file__).resolve().parent / "mic_integrity.onnx"
        self.onnx_path = Path(onnx_path)
        self.sess = ort.InferenceSession(str(self.onnx_path), providers=["CPUExecutionProvider"])
        self.input_name = self.sess.get_inputs()[0].name
        self.debounce_windows = max(1, int(debounce_windows))
        self.min_alert_confidence = float(min_alert_confidence)
        self._history: Dict[str, deque] = {}

    def reset_student(self, student_id: str) -> None:
        self._history.pop(student_id, None)

    def predict(
        self,
        features: MicWindowFeatures | Dict[str, float],
        student_id: Optional[str] = None,
    ) -> MicGuardDecision:
        if isinstance(features, MicWindowFeatures):
            vec = np.asarray([features.to_vector()], dtype=np.float32)
        else:
            vec = np.asarray([[float(features[name]) for name in FEATURE_NAMES]], dtype=np.float32)

        outputs = self.sess.run(None, {self.input_name: vec})
        pred_id = int(np.asarray(outputs[0]).reshape(-1)[0])
        probs_raw = np.asarray(outputs[1], dtype=np.float32).reshape(-1)

        label = ID_TO_LABEL[pred_id]
        confidence = float(probs_raw[pred_id]) if pred_id < len(probs_raw) else 1.0
        alert_type, message = ALERT_MAP[label]
        probs = {LABELS[i]: round(float(probs_raw[i]), 4) for i in range(min(len(LABELS), len(probs_raw)))}

        # Production debounce: require N consecutive windows with the same alert label
        debounced_alert = "NONE"
        if student_id is not None:
            hist = self._history.setdefault(student_id, deque(maxlen=self.debounce_windows))
            hist.append((label, confidence))
            if (
                alert_type != "NONE"
                and len(hist) == self.debounce_windows
                and all(lbl == label and c >= self.min_alert_confidence for lbl, c in hist)
            ):
                debounced_alert = alert_type
        elif alert_type != "NONE" and confidence >= self.min_alert_confidence:
            debounced_alert = alert_type

        return MicGuardDecision(
            label=label,
            confidence=round(confidence, 4),
            alert_type=alert_type,
            debounced_alert_type=debounced_alert,
            message=message,
            probabilities=probs,
        )

    @staticmethod
    def check_phase0_active_bleed(
        speaking_student_id: str,
        mic_rms_db_by_student: Dict[str, float],
        noise_floor_db_by_student: Dict[str, float],
        bleed_snr_threshold_db: float = 10.0,
    ) -> List[Dict[str, str | float]]:
        """Phase 0 Active Bleed Test: call while `speaking_student_id` reads their enrollment prompt."""
        warnings: List[Dict[str, str | float]] = []
        for other_id, rms_val in mic_rms_db_by_student.items():
            if other_id == speaking_student_id:
                continue
            nf = noise_floor_db_by_student.get(other_id, -45.0)
            bleed_snr = float(rms_val - nf)
            if bleed_snr >= bleed_snr_threshold_db:
                warnings.append(
                    {
                        "speaking_student": speaking_student_id,
                        "affected_mic_student": other_id,
                        "bleed_snr_db": round(bleed_snr, 2),
                        "alert_type": "WARNING_PROXIMITY_PHASE0",
                        "message": (
                            f"Pha 0: Giọng của {speaking_student_id} lọt mạnh sang mic {other_id} "
                            f"(+{bleed_snr:.1f} dB trên nền) — vui lòng ngồi giãn khoảng cách hoặc giảm mic gain."
                        ),
                    }
                )
        return warnings

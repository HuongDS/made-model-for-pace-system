"""Lightweight CPU ONNX Runtime Adapter for Phase 0 & Exam Runtime Monitoring."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import onnxruntime as ort

from src.schema import FEATURE_NAMES, ID_TO_LABEL, LABELS, MicWindowFeatures, extract_feature_vector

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
class MicGuardDecision:
    label: str
    confidence: float
    alert_type: str
    message: str
    probabilities: Dict[str, float]


class MicIntegrityGuard:
    """Drop-in CPU ONNX runtime guard for 1-student-per-machine exam sessions."""

    def __init__(self, onnx_path: str | Path) -> None:
        self.onnx_path = Path(onnx_path)
        self.sess = ort.InferenceSession(str(self.onnx_path), providers=["CPUExecutionProvider"])
        self.input_name = self.sess.get_inputs()[0].name

    def predict(self, features: MicWindowFeatures | Dict[str, float]) -> MicGuardDecision:
        if isinstance(features, MicWindowFeatures):
            vec = np.asarray([features.to_vector()], dtype=np.float32)
        else:
            vec = np.asarray([extract_feature_vector(features)], dtype=np.float32)

        outputs = self.sess.run(None, {self.input_name: vec})
        pred_id = int(np.asarray(outputs[0]).reshape(-1)[0])
        probs_raw = np.asarray(outputs[1], dtype=np.float32).reshape(-1)

        label = ID_TO_LABEL[pred_id]
        confidence = float(probs_raw[pred_id]) if pred_id < len(probs_raw) else 1.0
        alert_type, message = ALERT_MAP[label]
        probs = {LABELS[i]: round(float(probs_raw[i]), 4) for i in range(min(len(LABELS), len(probs_raw)))}

        return MicGuardDecision(
            label=label,
            confidence=round(confidence, 4),
            alert_type=alert_type,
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
        """Phase 0 Active Bleed Test:
        While `speaking_student_id` reads their 6s enrollment prompt, check if any OTHER
        student's mic picks up a strong signal above its own noise floor.
        """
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

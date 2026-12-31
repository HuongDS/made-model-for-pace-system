"""Feature schema and canonical label definitions for Mic Integrity Guard (v3 Gain-Invariant)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

LABELS: List[str] = [
    "OWNER_OK",         # 0: Đúng chủ máy nói bình thường
    "PEER_BLEED",       # 1: Lọt giọng SV khác trong phòng -> cảnh báo ngồi quá gần
    "UNKNOWN_VOICE",    # 2: Giọng lạ không thuộc phòng thi -> cảnh báo bất thường/gian lận
    "NOISE_UNCERTAIN",  # 3: Nhiễu nền / tạp âm / tín hiệu chưa đủ tin cậy -> bỏ qua
]

LABEL_TO_ID: Dict[str, int] = {label: idx for idx, label in enumerate(LABELS)}
ID_TO_LABEL: Dict[int, str] = {idx: label for idx, label in enumerate(LABELS)}

# v3: 12 đặc trưng BẤT BIẾN VỚI ĐỘ LỚN MIC (Gain-Invariant)
# Đã loại bỏ 4 cột dBFS tuyệt đối (self_rms_db, self_noise_floor_db, max_peer_rms_db, matched_peer_rms_db)
# để model hoạt động ổn định trên mọi loại laptop/điện thoại có độ nhạy mic to/nhỏ khác nhau.
FEATURE_NAMES: List[str] = [
    # --- Nhóm 1: Speaker Embedding (WeSpeaker ResNet34-LM) ---
    "sim_owner",                   # Cosine similarity với giọng chủ máy
    "max_sim_peer",                # Cosine similarity cao nhất với các SV khác trong phòng
    "second_sim_peer",             # Cosine similarity cao thứ 2 với các SV khác
    "margin_owner_peer",           # sim_owner - max_sim_peer
    "sim_peer_gap",                # max_sim_peer - second_sim_peer
    "enroll_sim_owner_peer",       # Độ giống vốn có giữa giọng chủ máy và peer khớp nhất ở Pha 0

    # --- Nhóm 2: Đặc trưng âm học tương đối (Gain-Invariant Single-Mic) ---
    "self_snr_db",                 # Tỷ số tín hiệu trên nền ồn (self_rms_db - self_noise_floor_db)
    "speech_activity_ratio",       # Tỷ lệ khung hình có tiếng nói trong cửa sổ 1.5s [0..1]
    "zero_crossing_rate",          # Tốc độ qua điểm 0

    # --- Nhóm 3: Đối chiếu đa mic tương đối (Gain-Invariant Cross-Mic Sync) ---
    "energy_ratio_self_peer_db",   # self_rms_db - max_peer_rms_db (chênh lệch dB giữa máy mình và máy bạn)
    "peer_vad_active_count",       # Số lượng mic bạn đang có tiếng nói mạnh tại cùng thời điểm
    "matched_vs_max_peer_diff_db", # matched_peer_rms_db - max_peer_rms_db (0 nếu bạn khớp nhất chính là mic to nhất)
]


def extract_feature_vector(feats: Dict[str, float]) -> List[float]:
    """Build the 12-dim v3 Gain-Invariant vector from any feature dict (backwards-compatible with v2 JSONL)."""
    if "matched_vs_max_peer_diff_db" in feats:
        diff_db = float(feats["matched_vs_max_peer_diff_db"])
    else:
        diff_db = float(feats.get("matched_peer_rms_db", -45.0)) - float(feats.get("max_peer_rms_db", -45.0))
    enriched = dict(feats)
    enriched["matched_vs_max_peer_diff_db"] = diff_db
    return [float(enriched[name]) for name in FEATURE_NAMES]


@dataclass
class MicWindowFeatures:
    """Strongly-typed container for a single 1.5s mic monitoring window.

    Keeps raw dBFS fields optional for logging/backwards compatibility while `to_vector()`
    emits strictly the 12 Gain-Invariant v3 features.
    """

    sim_owner: float
    max_sim_peer: float
    second_sim_peer: float
    margin_owner_peer: float
    sim_peer_gap: float
    enroll_sim_owner_peer: float
    self_rms_db: float
    self_noise_floor_db: float
    self_snr_db: float
    speech_activity_ratio: float
    zero_crossing_rate: float
    max_peer_rms_db: float
    energy_ratio_self_peer_db: float
    peer_vad_active_count: float
    matched_peer_rms_db: float

    @property
    def matched_vs_max_peer_diff_db(self) -> float:
        return float(self.matched_peer_rms_db - self.max_peer_rms_db)

    def to_vector(self) -> List[float]:
        return [float(getattr(self, name)) for name in FEATURE_NAMES]

    def to_dict(self) -> Dict[str, float]:
        d = {name: float(getattr(self, name)) for name in FEATURE_NAMES}
        # Also keep raw dBFS fields for diagnostic logging
        d["self_rms_db"] = float(self.self_rms_db)
        d["self_noise_floor_db"] = float(self.self_noise_floor_db)
        d["max_peer_rms_db"] = float(self.max_peer_rms_db)
        d["matched_peer_rms_db"] = float(self.matched_peer_rms_db)
        return d

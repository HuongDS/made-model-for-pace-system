"""Feature schema and canonical label definitions for Mic Integrity Guard."""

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

# 15 đặc trưng kết hợp 3 nhóm: Embedding (CAM++) + Âm học + Đối chiếu đa mic (Cross-Mic Sync)
FEATURE_NAMES: List[str] = [
    # --- Nhóm 1: Speaker Embedding (WeSpeaker CAM++) ---
    "sim_owner",                # Cosine similarity giữa cửa sổ hiện tại và giọng chủ máy
    "max_sim_peer",             # Cosine similarity cao nhất với các SV khác trong phòng
    "second_sim_peer",          # Cosine similarity cao thứ 2 với các SV khác
    "margin_owner_peer",        # sim_owner - max_sim_peer
    "sim_peer_gap",             # max_sim_peer - second_sim_peer (độ rõ ràng của peer khớp nhất)
    "enroll_sim_owner_peer",    # Độ giống vốn có giữa giọng chủ máy và peer khớp nhất ở Pha 0

    # --- Nhóm 2: Đặc trưng âm học cục bộ (Single-Mic Acoustics) ---
    "self_rms_db",              # Mức năng lượng RMS (dBFS) trên mic chủ máy
    "self_noise_floor_db",      # Ngưỡng nhiễu nền của mic chủ máy đo ở Pha 0 (dBFS)
    "self_snr_db",              # Ước lượng SNR = self_rms_db - self_noise_floor_db
    "speech_activity_ratio",    # Tỷ lệ khung hình có tiếng nói trong cửa sổ 1.5s [0..1]
    "zero_crossing_rate",       # Tốc độ qua điểm 0 (giúp phân biệt nhiễu/gió với tiếng nói)

    # --- Nhóm 3: Đối chiếu đa mic (Cross-Mic Sync — lợi thế kiến trúc mỗi SV 1 máy) ---
    "max_peer_rms_db",          # Mức RMS cao nhất trong các mic SV khác tại cùng cửa sổ thời gian
    "energy_ratio_self_peer_db",# self_rms_db - max_peer_rms_db (âm sâu => nguồn âm ở mic bạn!)
    "peer_vad_active_count",    # Số lượng mic khác đang có tiếng nói mạnh tại cùng thời điểm
    "matched_peer_rms_db",      # Mức RMS tại đúng mic của SV có max_sim_peer cao nhất
]


@dataclass
class MicWindowFeatures:
    """Strongly-typed container for a single 1.5s mic monitoring window."""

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

    def to_vector(self) -> List[float]:
        return [float(getattr(self, name)) for name in FEATURE_NAMES]

    def to_dict(self) -> Dict[str, float]:
        return {name: float(getattr(self, name)) for name in FEATURE_NAMES}

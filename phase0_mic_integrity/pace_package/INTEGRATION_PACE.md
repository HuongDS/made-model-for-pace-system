# Hướng dẫn Đóng gói & Gắn `mic_integrity.onnx` (v3) sang Repo `WhisperLiveKit-PACE`

Thư mục `pace_package/` này là **gói thành phẩm độc lập 100%** (không phụ thuộc `src.*`, chỉ dùng `numpy` và `onnxruntime` vốn đã có sẵn trong Docker của `WhisperLiveKit-PACE`).

---

## Bước 1: Copy 3 file sang repo `WhisperLiveKit-PACE`
Copy toàn bộ 3 file trong `phase0_mic_integrity\pace_package\` vào thư mục `whisperlivekit/pace/` của repo `WhisperLiveKit`:

```text
WhisperLiveKit/
└── whisperlivekit/
    └── pace/
        ├── voiceprint.py           # (file có sẵn của PACE)
        ├── mic_integrity.onnx      # <-- Copy sang (1.67 MB, bản v3 Gain-Invariant)
        ├── metadata.json           # <-- Copy sang (thông tin version & 12 features)
        └── mic_integrity_guard.py  # <-- Copy sang (class MicIntegrityGuard độc lập)
```

*(Lưu ý: Không cần cài thêm thư viện Python nào mới trong `Dockerfile` / `requirements.txt` của PACE!)*

---

## Bước 2: Gắn vào Pha 0 (Active Bleed Test khi đăng ký giọng)
Trong lúc SV A chạy `enroll_student()` ở `voiceprint.py`, truyền mức `rms_db` hiện tại và `noise_floor_db` của tất cả các máy trong phòng vào hàm tĩnh `check_phase0_active_bleed`:

```python
from whisperlivekit.pace.mic_integrity_guard import MicIntegrityGuard

warnings = MicIntegrityGuard.check_phase0_active_bleed(
    speaking_student_id="SV_A",
    mic_rms_db_by_student={"SV_A": -18.0, "SV_B": -30.0, "SV_C": -44.0},
    noise_floor_db_by_student={"SV_A": -45.0, "SV_B": -45.0, "SV_C": -45.0},
    bleed_snr_threshold_db=10.0,
)
# Nếu warnings khác rỗng -> gửi event cảnh báo ngồi quá gần sang PACE-BE
```

---

## Bước 3: Gắn vào Luồng Thi Realtime (chạy xuyên suốt buổi thi)
Khởi tạo **1 lần duy nhất** khi server PACE startup (tự tìm `mic_integrity.onnx` nằm cùng thư mục):

```python
from whisperlivekit.pace.mic_integrity_guard import MicIntegrityGuard, MicWindowFeatures

mic_guard = MicIntegrityGuard(debounce_windows=2, min_alert_confidence=0.60)
```

Cứ mỗi cửa sổ 1.5s sau khi `voiceprint.py` (WeSpeaker `resnet34-LM`) đã trích vector 256 chiều và tính độ giống với chủ máy (`sim_owner`) + các bạn cùng phòng (`max_sim_peer`, `second_sim_peer`):

```python
feats = MicWindowFeatures(
    sim_owner=sim_owner,
    max_sim_peer=max_sim_peer,
    second_sim_peer=second_sim_peer,
    margin_owner_peer=sim_owner - max_sim_peer,
    sim_peer_gap=max_sim_peer - second_sim_peer,
    enroll_sim_owner_peer=enroll_sim_owner_peer,
    self_snr_db=self_rms_db - self_noise_floor_db,
    speech_activity_ratio=vad_ratio,
    zero_crossing_rate=zcr,
    energy_ratio_self_peer_db=self_rms_db - max_peer_rms_db,
    peer_vad_active_count=float(active_peer_count),
    matched_vs_max_peer_diff_db=matched_peer_rms_db - max_peer_rms_db,
)

decision = mic_guard.predict(feats, student_id=student_id)

if decision.debounced_alert_type != "NONE":
    # Bắn JSON event nhẹ sang PACE-BE để hiện cảnh báo lên UI:
    event = {
        "student_id": student_id,
        "alert_type": decision.debounced_alert_type,  # "WARNING_PROXIMITY" hoặc "ALERT_UNKNOWN_SPEAKER"
        "label": decision.label,
        "confidence": decision.confidence,
        "message": decision.message,
    }
```

---

## Bước 4: Kiểm tra nhanh sau khi copy sang `WhisperLiveKit`
Chạy thử 1 lệnh trong môi trường Python / Docker của `WhisperLiveKit`:
```bash
python -c "from whisperlivekit.pace.mic_integrity_guard import MicIntegrityGuard; g = MicIntegrityGuard(); print('PACE MicIntegrityGuard OK:', g.onnx_path)"
```

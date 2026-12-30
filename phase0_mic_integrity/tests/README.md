# Hướng dẫn Test Model `mic_integrity.onnx` (Nhánh `test/phase0-mic-integrity`)

## 1. Test nhanh 5 kịch bản + đo độ trễ CPU (chạy ngay, không cần thu âm)
Từ thư mục gốc `d:\TaiLieu_SP27\made_model`:
```powershell
.\case-01\harness\.venv\Scripts\python.exe phase0_mic_integrity\tests\test_scenarios.py
```

Kiểm tra trực tiếp:
- `OWNER_OK` (chủ máy nói rõ)
- `PEER_BLEED` (bạn ngồi gần lọt giọng rõ & lọt giọng far-field bị méo embedding)
- `UNKNOWN_VOICE` (giọng lạ xuất hiện khi các mic khác im lặng)
- `NOISE_UNCERTAIN` (nhiễu nền)
- `check_phase0_active_bleed` (cảnh báo ngồi gần ngay từ Pha 0)
- Độ trễ p50 / p95 trên CPU máy của bạn.

---

## 2. Test với file audio thu thật (`.wav` / `.mp3` từ laptop hoặc điện thoại)
*(Cần có `librosa`, `soundfile`, `huggingface_hub`, `onnxruntime` trong Python environment của bạn).*

Ví dụ thu 2 máy (chủ máy A và bạn B ngồi gần nhau):
```powershell
python phase0_mic_integrity\tests\test_real_audio.py `
  --enroll-owner path\to\sv_a_enroll.wav `
  --enroll-peer path\to\sv_b_enroll.wav `
  --self-mic path\to\mic_a_luc_thi.wav `
  --peer-mic path\to\mic_b_luc_thi.wav
```

Nếu chỉ muốn test trường hợp **chủ máy nói** hoặc **người lạ nói vào mic A** (các mic khác im lặng), chỉ cần bỏ qua `--peer-mic`:
```powershell
python phase0_mic_integrity\tests\test_real_audio.py `
  --enroll-owner path\to\sv_a_enroll.wav `
  --enroll-peer path\to\sv_b_enroll.wav `
  --self-mic path\to\mic_a_co_nguoi_la.wav
```

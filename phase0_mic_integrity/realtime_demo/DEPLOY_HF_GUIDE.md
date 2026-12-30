# Hướng dẫn Deploy Realtime Demo lên Hugging Face Spaces (Miễn phí 100%)

## Bước 1: Gom gói sẵn các file cần upload (1 lệnh)
Chạy trong PowerShell tại `d:\TaiLieu_SP27\made_model`:
```powershell
powershell -ExecutionPolicy Bypass -File phase0_mic_integrity\realtime_demo\prepare_hf_space.ps1
```
Lệnh này tự gom đầy đủ `Dockerfile`, `README.md`, `requirements.txt`, `server.py`, `index.html`, `mic_integrity.onnx` (bản v2) và `src/` vào thư mục `phase0_mic_integrity\hf_space_bundle\`.

## Bước 2: Tạo Hugging Face Space (Docker Free)
1. Vào https://huggingface.co/new-space
2. Đặt tên Space (ví dụ: `phase0-mic-integrity-demo`)
3. Chọn **Select the Space SDK: `Docker`** $\rightarrow$ chọn template **Blank**
4. Chọn Hardware: **CPU basic (2 vCPU · 16 GB) — Free**
5. Chọn **Public** (hoặc Private nếu chỉ muốn 2 bạn có tài khoản HF vào) $\rightarrow$ bấm **Create Space**.

## Bước 3: Upload lên Space (chọn 1 trong 2 cách)
- **Cách nhanh nhất (không cần Git token):**
  - Vào tab **Files** của Space vừa tạo $\rightarrow$ bấm **+ Contribute $\rightarrow$ Upload files**.
  - Kéo-thả toàn bộ file và thư mục `src/` bên trong `phase0_mic_integrity\hf_space_bundle\` vào $\rightarrow$ bấm **Commit changes to main**.
- **Hoặc dùng Git CLI:**
  ```powershell
  cd phase0_mic_integrity\hf_space_bundle
  git init
  git remote add origin https://huggingface.co/spaces/<YOUR_HF_USERNAME>/phase0-mic-integrity-demo
  git add .
  git commit -m "deploy phase0 mic integrity realtime demo v2"
  git push -f origin main
  ```

## Bước 4: Đợi build (~2–3 phút) & Test Realtime 2 máy!
- Khi Space chuyển sang trạng thái **Running**, bạn sẽ có link HTTPS chuẩn:
  `https://<YOUR_HF_USERNAME>-phase0-mic-integrity-demo.hf.space`
- Gửi link này cho bạn của bạn:
  1. Cả 2 cùng nhập chung `Room ID` (ví dụ `phong-thi-1`), nhập khác `Mã SV` (`SV_A` và `SV_B`) $\rightarrow$ bấm **Kết nối & Mở Mic**.
  2. Lần lượt bấm **Bước 1: Đo nhiễu nền (3s)** $\rightarrow$ **Bước 2: Đăng ký giọng nói (6s)**.
  3. Cả 2 bấm **Bước 3: Bắt đầu giám sát Realtime** rồi test nói chuyện / ngồi sát nhau / gọi người thứ 3 nói vào mic!

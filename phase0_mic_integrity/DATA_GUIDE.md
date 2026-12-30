# Hướng dẫn Chuẩn bị Dữ liệu & Chạy Train trên Kaggle Notebooks

## 1. Ai chuẩn bị dữ liệu?
**Bạn KHÔNG cần tự tải bất kỳ bộ dữ liệu nặng nào về máy cá nhân.**  
Script [download_data.py](file:///d:/TaiLieu_SP27/made_model/phase0_mic_integrity/src/download_data.py) đã được viết sẵn để **tự động tải trực tiếp trên Kaggle** trong lúc chạy:

| Bộ dữ liệu | Nguồn | Trạng thái tải | Bạn cần làm gì? |
| :--- | :--- | :--- | :--- |
| **VIVOS** (tiếng Việt, 65 người nói) | HuggingFace (`ailab-hcmus/vivos` / fallback `Martha-987/vivos`) | **Tự động 100%** | Không cần làm gì |
| **Common Voice VI (v22 / v26 Parquet mirror)** | HuggingFace (`fsicoli/common_voice_22_0` / fallback `deepdml/common_voice_26_0`) | **Tự động 100%** | Không cần làm gì |
| **OpenSLR RIRS_NOISES** (vang phòng & nhiễu điểm) | `openslr.org/resources/28` | **Tự động 100%** | Không cần làm gì |
| **OpenSLR MUSAN** (tạp âm môi trường) | `openslr.org/resources/17` | **Tự động 100%** | Không cần làm gì |

> **Lưu ý về Mozilla Common Voice:** Từ tháng 10/2025, repo gốc `mozilla-foundation/common_voice_17_0` trên HuggingFace đã bị làm trống và chuyển sang Mozilla Data Collective. Do đó script đã được cập nhật sang **bản mirror Parquet mới nhất (`fsicoli/common_voice_22_0` / `deepdml/common_voice_26_0`)**, tải trực tiếp không cần `HF_TOKEN` hay tải tay.

---

## 2. (Tùy chọn) Gắn `HF_TOKEN` để tăng tốc tải HuggingFace
Bạn **không bắt buộc** phải có `HF_TOKEN` nữa. Tuy nhiên, nếu muốn tránh giới hạn tốc độ tải (rate-limit) của HuggingFace trên Kaggle:

1. Vào [HuggingFace Settings $\rightarrow$ Access Tokens](https://huggingface.co/settings/tokens) $\rightarrow$ **Create new token** (quyền **Read**).
2. Trên **Kaggle Notebook**, mở menu **Add-ons $\rightarrow$ Secrets $\rightarrow$ Add a new secret**:
   - **Label:** `HF_TOKEN`
   - **Value:** dán token `hf_xxxxxxxxx` của bạn rồi bật tích chọn (Attach to notebook).

---

## 3. Quy trình chạy Train trên Kaggle Notebooks (Miễn phí GPU)

1. Push nhánh `feat/phase0-mic-integrity` lên GitHub repo của bạn:
   ```powershell
   git add phase0_mic_integrity
   git commit -m "feat: add standalone phase0 mic integrity training pipeline"
   git push -u origin feat/phase0-mic-integrity
   ```
2. Vào [Kaggle Notebooks](https://www.kaggle.com/code) $\rightarrow$ **New Notebook** $\rightarrow$ **File $\rightarrow$ Import Notebook** và tải lên file [kaggle_train_pipeline.ipynb](file:///d:/TaiLieu_SP27/made_model/phase0_mic_integrity/notebooks/kaggle_train_pipeline.ipynb).
3. Ở thanh cấu hình bên phải (Notebook options):
   - **Accelerator:** chọn `GPU T4 x2` (hoặc `GPU P100`) để chạy WeSpeaker CAM++ siêu nhanh.
   - **Internet:** bật `ON`.
4. Sửa dòng `REPO_URL` ở Cell 1 thành link GitHub repo của bạn.
5. Bấm **Save Version $\rightarrow$ Save & Run All (Commit)** để Kaggle tự chạy ngầm toàn bộ pipeline kể cả khi bạn tắt máy.
6. Khi chạy xong, vào tab **Output** của phiên chạy Kaggle để tải về 3 file thành phẩm:
   - `mic_integrity.onnx` (model nhẹ vài trăm KB, chạy CPU < 5ms)
   - `metrics.json` (báo cáo Macro-F1, Recall, Confusion Matrix, Latency & SLA)
   - `metadata.json` (danh sách feature & nhãn chuẩn)

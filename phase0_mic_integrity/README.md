# Phase 0 & Mic Integrity Guard (Standalone — 1 Student / 1 Machine)

Project độc lập trên nhánh `feat/phase0-mic-integrity` (tách biệt hoàn toàn khỏi `case-01/harness/`) dùng để huấn luyện và xuất model **CPU ONNX** giám sát độ sạch micro cho kiến trúc **mỗi sinh viên 1 máy**.

## Nhiệm vụ của Model
Kết hợp **WeSpeaker CAM++** (embedding giọng nói) + **Đặc trưng âm học cục bộ** + **Đối chiếu năng lượng đa mic (Cross-Mic Sync)** để phân biệt chính xác 4 trạng thái:
1. `OWNER_OK` — Đúng giọng chủ máy.
2. `PEER_BLEED` — Lọt giọng từ SV khác trong phòng $\rightarrow$ **Cảnh báo các sinh viên đang ngồi quá gần nhau**.
3. `UNKNOWN_VOICE` — Xuất hiện giọng lạ không thuộc phòng thi $\rightarrow$ **Cảnh báo có giọng nói lạ xuất hiện vào mic**.
4. `NOISE_UNCERTAIN` — Nhiễu nền / tạp âm / tín hiệu quá ngắn $\rightarrow$ Bỏ qua (chống spam cảnh báo).

## Cấu trúc thư mục
```text
phase0_mic_integrity/
├── configs/
│   └── default.yaml                 # Cấu hình dataset, phòng thi mô phỏng, CAM++, LightGBM & SLA
├── notebooks/
│   └── kaggle_train_pipeline.ipynb  # Notebook chạy trọn gói trên Kaggle GPU
├── src/
│   ├── schema.py                    # 15 features & 4 nhãn chuẩn
│   ├── download_data.py             # Tự tải VIVOS, Common Voice VI, RIRS_NOISES, MUSAN
│   ├── campp_extractor.py           # Wrapper WeSpeaker CAM++ (tự nhận GPU/CPU)
│   ├── simulate_exam_room.py        # Mô phỏng phòng thi 4-5 máy (pyroomacoustics + AGC + nhiễu)
│   ├── train_and_export.py          # Train LightGBM/MLP/LogReg -> Export ONNX -> Kiểm định SLA
│   └── runtime_adapter.py           # Class MicIntegrityGuard chạy CPU ONNX + Active Bleed Test Pha 0
├── DATA_GUIDE.md                    # Hướng dẫn chi tiết dữ liệu & chạy trên Kaggle
└── requirements.txt
```

## Bắt đầu nhanh
Xem hướng dẫn chi tiết tại [DATA_GUIDE.md](file:///d:/TaiLieu_SP27/made_model/phase0_mic_integrity/DATA_GUIDE.md).

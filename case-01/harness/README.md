# Case-01 ML Training & Evaluation Harness (Nhóm 1 — CPU ONNX)

Khung tự động hóa huấn luyện, xuất ONNX, chấm độc lập trên tập `Golden Test` khóa cứng, và quyết định `KEEP / DISCARD` cho các model nhỏ của **Case-01**.

## Cấu trúc thư mục
- `configs/` — File YAML cấu hình tham số & ngưỡng SLA (Model Chỉ Huy chỉ sửa file ở đây).
- `core/` — Hợp đồng chuẩn (`contract.py`), schema (`schema.py`) và cổng `Keep / Discard` + `ModelRegistry` (`gate.py`).
- `data/router_intent/` — Dữ liệu `train.jsonl`, `val.jsonl`, `golden_test.jsonl` (khóa).
- `tasks/router_intent/` — Worker 1 (`task.py`) và ONNX Runtime Adapter (`adapter.py`) để cắm trực tiếp vào Case-01.
- `runner.py` — Lệnh chạy 1 chạm: `Load -> Train -> Export ONNX -> Eval -> Keep/Discard`.
- `commander_stub.py` — Điểm cắm cho Commander LLM đọc báo cáo lỗi tập Val.

## Cách chạy nhanh (PowerShell)
```powershell
cd d:\TaiLieu_SP27\made_model\case-01\harness
.\.venv\Scripts\python.exe data\router_intent\generate_starter_data.py
.\.venv\Scripts\python.exe runner.py --config configs\router_intent.yaml
```

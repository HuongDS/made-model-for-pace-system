"""Commander Model Stub — shows how an LLM Orchestrator drives the Harness loop.

Nguyên tắc an toàn:
  - Commander CHỈ đọc `last_commander_report.json` (chỉ có metrics & lỗi tập Val).
  - Commander KHÔNG BAO GIỜ đọc `golden_test.jsonl`.
  - Sau khi phân tích lỗi tập Val, Commander chỉ sửa `configs/<task>.yaml` rồi gọi lại `runner.py`.
"""

from __future__ import annotations

import json
from pathlib import Path


def inspect_last_report(task_name: str = "router_intent") -> None:
    root = Path(__file__).resolve().parent
    report_path = root / "registry" / task_name / "last_commander_report.json"
    if not report_path.exists():
        print("Chưa có báo cáo nào. Hãy chạy `python runner.py` trước.")
        return

    report = json.loads(report_path.read_text(encoding="utf-8"))
    print("=== COMMANDER INPUT REPORT (SAFE: NO GOLDEN TEST SAMPLES) ===")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    inspect_last_report()

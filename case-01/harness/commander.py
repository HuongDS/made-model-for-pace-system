"""Commander Orchestrator — drives multi-round ML experiments through the Harness.

Chạy 1 lệnh để thấy toàn bộ vòng lặp Commander + Harness:
  python commander.py --task router_intent --reset-baseline

Cơ chế hoạt động:
  1. Commander đề xuất cấu hình (thuật toán ML + hyperparameters) cho từng vòng.
  2. Harness chạy độc lập: Train -> Export ONNX -> Chấm Val & Golden Test (khóa).
  3. Cổng Keep/Discard chỉ giữ bản vượt Baseline và ghi vào Registry.
  4. Commander đọc lỗi tập Val (KHÔNG thấy tập Golden Test) để tổng hợp bảng xếp hạng.
"""

from __future__ import annotations

import argparse
import copy
import shutil
from pathlib import Path
from typing import Any

import yaml

from runner import run_harness_from_config

# Experiment search plan orchestrated by Commander across 4 ML families
ROUTER_EXPERIMENT_PLAN: list[dict[str, Any]] = [
    {
        "name": "R1: Naive Bayes (Baseline yếu)",
        "hypothesis": "Khởi tạo baseline nhanh bằng MultinomialNB với unigram (ngram 1..1).",
        "model": {
            "type": "tfidf_nb",
            "ngram_min": 1,
            "ngram_max": 1,
            "max_features": 1000,
            "sublinear_tf": False,
            "alpha": 1.0,
        },
    },
    {
        "name": "R2: LogReg (C=0.3, unigram)",
        "hypothesis": "Chuyển sang LogisticRegression nhưng regularization mạnh (C=0.3) để kiểm tra underfit.",
        "model": {
            "type": "tfidf_logreg",
            "ngram_min": 1,
            "ngram_max": 1,
            "max_features": 1500,
            "sublinear_tf": True,
            "C": 0.3,
            "class_weight": "balanced",
            "max_iter": 1000,
        },
    },
    {
        "name": "R3: SGD Linear (alpha=1e-3)",
        "hypothesis": "Thử SGDClassifier (log_loss) với bigram (1..2) để bắt cụm từ tiếng Việt.",
        "model": {
            "type": "tfidf_sgd",
            "ngram_min": 1,
            "ngram_max": 2,
            "max_features": 3000,
            "sublinear_tf": True,
            "alpha": 0.001,
            "class_weight": "balanced",
            "max_iter": 1000,
        },
    },
    {
        "name": "R4: Neural Net MLP (64 hidden)",
        "hypothesis": "Thử mạng nơ-ron nhỏ MLPClassifier (64 units) trên TF-IDF bigram.",
        "model": {
            "type": "tfidf_mlp",
            "ngram_min": 1,
            "ngram_max": 2,
            "max_features": 2500,
            "sublinear_tf": True,
            "hidden_units": 64,
            "alpha": 0.001,
            "max_iter": 250,
        },
    },
    {
        "name": "R5: LogReg (C=3.0, bigram)",
        "hypothesis": "Mở rộng C=3.0 + sublinear TF-IDF bigram để tách rạch ròi REPEAT vs CLARIFY.",
        "model": {
            "type": "tfidf_logreg",
            "ngram_min": 1,
            "ngram_max": 2,
            "max_features": 3500,
            "sublinear_tf": True,
            "C": 3.0,
            "class_weight": "balanced",
            "max_iter": 1000,
        },
    },
    {
        "name": "R6: LogReg (C=8.0, trigram)",
        "hypothesis": "Tăng lên trigram (1..3) + C=8.0 để kiểm tra có vượt được R5 hay bị overfit.",
        "model": {
            "type": "tfidf_logreg",
            "ngram_min": 1,
            "ngram_max": 3,
            "max_features": 5000,
            "sublinear_tf": True,
            "C": 8.0,
            "class_weight": "balanced",
            "max_iter": 1000,
        },
    },
]


def run_commander_loop(task_name: str, reset_baseline: bool = False) -> None:
    root = Path(__file__).resolve().parent
    base_cfg_path = root / "configs" / f"{task_name}.yaml"
    base_cfg = yaml.safe_load(base_cfg_path.read_text(encoding="utf-8"))

    if reset_baseline:
        reg_dir = root / "registry" / task_name
        if reg_dir.exists():
            shutil.rmtree(reg_dir)
        print(f"[COMMANDER] Đã reset baseline cũ của '{task_name}' để đua công bằng từ đầu.\n")

    plan = ROUTER_EXPERIMENT_PLAN
    rows: list[dict[str, Any]] = []

    print("=" * 88)
    print(f" COMMANDER + HARNESS MULTI-ROUND LOOP | TASK: {task_name} ({len(plan)} vòng)")
    print("=" * 88)

    for idx, exp in enumerate(plan, start=1):
        cfg = copy.deepcopy(base_cfg)
        cfg["model"] = exp["model"]

        print(f"\n--- Vòng {idx}/{len(plan)}: {exp['name']} ---")
        print(f"  [Commander] Giả thuyết: {exp['hypothesis']}")

        res = run_harness_from_config(cfg, verbose=False)
        val_f1 = res["val_metrics"]["metrics"]["macro_f1"]
        val_errs = len(res["val_metrics"]["val_error_samples"])
        test_f1 = res["test_metrics"]["metrics"]["macro_f1"]
        p95_ms = res["test_metrics"]["p95_latency_ms"]
        dec = res["decision"]["decision"]
        sla = "PASS" if res["decision"]["sla_passed"] else "FAIL"
        size_kb = res["size_kb"]

        print(
            f"  [Harness]   Val F1={val_f1:.4f} (lỗi={val_errs}) | "
            f"Golden Test F1={test_f1:.4f} | p95={p95_ms:.3f}ms | ONNX={size_kb}KB"
        )
        print(f"  [Gate]      ==> {dec} (SLA: {sla}) | {res['decision']['reason']}")

        if val_errs > 0:
            sample_err = res["val_metrics"]["val_error_samples"][0]
            print(
                f"  [Val Error] VD lỗi để Commander soi: '{sample_err['text']}' "
                f"(Đúng={sample_err['true_label']}, Đoán={sample_err['pred_label']})"
            )

        rows.append(
            {
                "round": f"R{idx}",
                "model": exp["model"]["type"],
                "val_f1": val_f1,
                "golden_f1": test_f1,
                "p95_ms": p95_ms,
                "size_kb": size_kb,
                "decision": dec,
                "sla": sla,
            }
        )

    print("\n" + "=" * 88)
    print(" BẢNG TỔNG KẾT CÁC VÒNG CHẠY (HARNESS LEADERBOARD)")
    print("=" * 88)
    print(
        f"{'Vòng':<5} | {'Model':<14} | {'Val F1':>7} | {'Golden F1':>9} | "
        f"{'p95(ms)':>7} | {'ONNX(KB)':>8} | {'Gate':<7} | {'SLA'}"
    )
    print("-" * 88)
    for r in rows:
        print(
            f"{r['round']:<5} | {r['model']:<14} | {r['val_f1']:>7.4f} | "
            f"{r['golden_f1']:>9.4f} | {r['p95_ms']:>7.3f} | {r['size_kb']:>8.1f} | "
            f"{r['decision']:<7} | {r['sla']}"
        )
    print("=" * 88)
    print(f"Model mạnh nhất đã tự động lưu tại: registry/{task_name}/best_model.onnx")


def main() -> None:
    parser = argparse.ArgumentParser(description="Commander Multi-Round ML Harness")
    parser.add_argument("--task", default="router_intent")
    parser.add_argument(
        "--reset-baseline",
        action="store_true",
        help="Xóa baseline cũ để xem toàn bộ quá trình KEEP/DISCARD từ vòng 1",
    )
    args = parser.parse_args()
    run_commander_loop(args.task, reset_baseline=args.reset_baseline)


if __name__ == "__main__":
    main()

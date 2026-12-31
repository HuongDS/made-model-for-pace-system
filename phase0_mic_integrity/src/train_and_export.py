"""Train Mic Integrity Classifier, export to CPU ONNX, and evaluate against SLA."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import onnxruntime as ort
import yaml
from sklearn.metrics import classification_report, confusion_matrix, f1_score, recall_score

from src.schema import FEATURE_NAMES, ID_TO_LABEL, LABEL_TO_ID, LABELS, extract_feature_vector


def load_xy(jsonl_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            xs.append(extract_feature_vector(row["features"]))
            ys.append(int(row["label_id"]))
    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.int64)


def train_model(x_train: np.ndarray, y_train: np.ndarray, cfg: Dict[str, Any]) -> Any:
    model_type = cfg["model"].get("type", "lightgbm")

    if model_type == "lightgbm":
        from lightgbm import LGBMClassifier

        params = cfg["model"].get("lightgbm", {})
        raw_cw = params.get("class_weight", "balanced")
        if isinstance(raw_cw, dict):
            class_weight = {int(k): float(v) for k, v in raw_cw.items()}
        else:
            class_weight = raw_cw

        clf = LGBMClassifier(
            objective="multiclass",
            num_class=len(LABELS),
            n_estimators=int(params.get("n_estimators", 300)),
            learning_rate=float(params.get("learning_rate", 0.05)),
            num_leaves=int(params.get("num_leaves", 23)),
            max_depth=int(params.get("max_depth", 6)),
            min_child_samples=int(params.get("min_child_samples", 30)),
            reg_lambda=float(params.get("reg_lambda", 2.0)),
            subsample=float(params.get("subsample", 0.85)),
            colsample_bytree=float(params.get("colsample_bytree", 0.80)),
            class_weight=class_weight,
            random_state=int(params.get("random_state", 42)),
            n_jobs=-1,
            verbose=-1,
        )
        clf.fit(x_train, y_train)
        return clf

    if model_type == "mlp":
        from sklearn.neural_network import MLPClassifier
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler

        clf = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "mlp",
                    MLPClassifier(
                        hidden_layer_sizes=(64, 32),
                        max_iter=300,
                        early_stopping=True,
                        random_state=int(cfg.get("seed", 42)),
                    ),
                ),
            ]
        )
        clf.fit(x_train, y_train)
        return clf

    if model_type == "logreg":
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler

        clf = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "logreg",
                    LogisticRegression(
                        max_iter=1000,
                        class_weight="balanced",
                        random_state=int(cfg.get("seed", 42)),
                    ),
                ),
            ]
        )
        clf.fit(x_train, y_train)
        return clf

    raise ValueError(f"Unsupported model.type: {model_type}")


def export_to_onnx(clf: Any, model_type: str, out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_features = len(FEATURE_NAMES)

    if model_type == "lightgbm":
        import onnxmltools
        from onnxmltools.convert.common.data_types import FloatTensorType

        initial_types = [("float_input", FloatTensorType([None, n_features]))]
        onnx_model = onnxmltools.convert_lightgbm(
            clf,
            initial_types=initial_types,
            target_opset=15,
            zipmap=False,
        )
        onnxmltools.utils.save_model(onnx_model, str(out_path))
    else:
        from skl2onnx import convert_sklearn
        from skl2onnx.common.data_types import FloatTensorType

        initial_types = [("float_input", FloatTensorType([None, n_features]))]
        onnx_model = convert_sklearn(
            clf,
            initial_types=initial_types,
            target_opset=15,
            options={id(clf): {"zipmap": False}},
        )
        out_path.write_bytes(onnx_model.SerializeToString())

    print(f"[ONNX] Exported model -> {out_path.resolve()} ({out_path.stat().st_size / 1024:.1f} KB)")
    return out_path


def evaluate_onnx(onnx_path: Path, x: np.ndarray, y: np.ndarray) -> Dict[str, Any]:
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name

    # Batch inference for metrics
    outputs = sess.run(None, {input_name: x})
    preds = np.asarray(outputs[0], dtype=np.int64).reshape(-1)

    # Single-sample latency benchmark on CPU (simulating real-time 1.5s window)
    latencies_ms = []
    n_bench = min(300, len(x))
    for i in range(n_bench):
        sample = x[i : i + 1]
        t0 = time.perf_counter()
        sess.run(None, {input_name: sample})
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    macro_f1 = float(f1_score(y, preds, average="macro", zero_division=0))
    per_class_recall = recall_score(y, preds, labels=list(range(len(LABELS))), average=None, zero_division=0)
    cm = confusion_matrix(y, preds, labels=list(range(len(LABELS))))

    bleed_id = LABEL_TO_ID["PEER_BLEED"]
    unk_id = LABEL_TO_ID["UNKNOWN_VOICE"]
    bleed_total = int(np.sum(cm[bleed_id]))
    bleed_as_unknown_rate = float(cm[bleed_id, unk_id] / max(bleed_total, 1))

    report = classification_report(
        y, preds, labels=list(range(len(LABELS))), target_names=LABELS, output_dict=True, zero_division=0
    )

    return {
        "macro_f1": round(macro_f1, 4),
        "unknown_recall": round(float(per_class_recall[unk_id]), 4),
        "bleed_recall": round(float(per_class_recall[bleed_id]), 4),
        "bleed_as_unknown_rate": round(bleed_as_unknown_rate, 4),
        "latency_p50_ms": round(float(np.percentile(latencies_ms, 50)), 3),
        "latency_p95_ms": round(float(np.percentile(latencies_ms, 95)), 3),
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
    }


def check_sla(test_metrics: Dict[str, Any], sla_cfg: Dict[str, Any]) -> Dict[str, Any]:
    checks = {
        "macro_f1": test_metrics["macro_f1"] >= float(sla_cfg["min_macro_f1"]),
        "unknown_recall": test_metrics["unknown_recall"] >= float(sla_cfg["min_unknown_recall"]),
        "bleed_recall": test_metrics["bleed_recall"] >= float(sla_cfg["min_bleed_recall"]),
        "bleed_as_unknown_rate": test_metrics["bleed_as_unknown_rate"]
        <= float(sla_cfg["max_bleed_as_unknown_rate"]),
        "p95_latency_ms": test_metrics["latency_p95_ms"] <= float(sla_cfg["max_p95_latency_ms"]),
    }
    return {"passed_all": all(checks.values()), "checks": checks}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Mic Integrity classifier and export ONNX.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--feature-dir", type=str, default="")
    parser.add_argument("--artifact-dir", type=str, default="")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    feat_dir = Path(args.feature_dir) if args.feature_dir else Path(cfg["paths"]["feature_dir"])
    art_dir = Path(args.artifact_dir) if args.artifact_dir else Path(cfg["paths"]["artifact_dir"])
    art_dir.mkdir(parents=True, exist_ok=True)

    x_train, y_train = load_xy(feat_dir / "train.jsonl")
    x_val, y_val = load_xy(feat_dir / "val.jsonl")
    x_test, y_test = load_xy(feat_dir / "test.jsonl")

    model_type = cfg["model"].get("type", "lightgbm")
    print(f"[TRAIN] Training {model_type} on {len(x_train)} samples ({len(FEATURE_NAMES)} features) ...")
    clf = train_model(x_train, y_train, cfg)

    onnx_path = export_to_onnx(clf, model_type, art_dir / "mic_integrity.onnx")

    val_metrics = evaluate_onnx(onnx_path, x_val, y_val)
    test_metrics = evaluate_onnx(onnx_path, x_test, y_test)
    sla_result = check_sla(test_metrics, cfg["sla"])

    summary = {
        "model_type": model_type,
        "feature_names": FEATURE_NAMES,
        "labels": LABELS,
        "val": val_metrics,
        "test": test_metrics,
        "sla": sla_result,
    }
    (art_dir / "metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    metadata = {
        "model_file": "mic_integrity.onnx",
        "feature_names": FEATURE_NAMES,
        "id_to_label": ID_TO_LABEL,
        "sample_rate": cfg["sample_rate"],
        "window_sec": cfg["simulation"]["window_sec"],
        "speaker_embedding_repo": cfg.get("speaker_embedding", {}).get(
            "hf_repo", "onnx-community/wespeaker-voxceleb-resnet34-LM"
        ),
    }
    (art_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n================ EVALUATION SUMMARY (TEST) ================")
    print(f"Macro-F1               : {test_metrics['macro_f1']:.4f}")
    print(f"PEER_BLEED Recall      : {test_metrics['bleed_recall']:.4f}")
    print(f"UNKNOWN_VOICE Recall   : {test_metrics['unknown_recall']:.4f}")
    print(f"Bleed -> Unknown Error : {test_metrics['bleed_as_unknown_rate']:.4f}")
    print(f"CPU ONNX p95 Latency   : {test_metrics['latency_p95_ms']:.3f} ms")
    print(f"SLA PASSED             : {sla_result['passed_all']} {sla_result['checks']}")
    print("===========================================================")


if __name__ == "__main__":
    main()

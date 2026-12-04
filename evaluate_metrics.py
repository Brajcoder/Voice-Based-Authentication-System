"""
Standalone metrics & confusion-matrix evaluation script for Voice-Based Authentication System.

Supports:
  1. Live VoxCeleb1 evaluation (`python evaluate_metrics.py --split test --model hybrid`)
  2. Instant report from saved evaluation JSONs (`python evaluate_metrics.py --from-json`)
"""

import argparse
import json
import time
from functools import partial
from pathlib import Path

import numpy as np
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve
import torch

from ml.evaluate_login import make_trials, score_trials
from ml.hybrid_model import HybridVoiceEmbeddingNet, extract_embedding_hybrid
from ml.model import VoiceEmbeddingCNN, extract_embedding, extract_embedding_cnn
from ml.speaker_splits import DATASET_PATH, SPLIT_FILE


def compute_classification_metrics(labels: list[int], scores: list[float], threshold: float) -> dict:
    """Compute confusion matrix and verification/classification metrics at a given threshold."""
    y_true = np.asarray(labels, dtype=int)
    y_score = np.asarray(scores, dtype=float)
    y_pred = (y_score >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    far = float(fp / max(1, fp + tn))
    frr = float(fn / max(1, fn + tp))
    accuracy = float((tp + tn) / max(1, len(y_true)))
    precision = float(tp / max(1, tp + fp))
    recall = float(tp / max(1, tp + fn))
    f1 = float(2 * precision * recall / max(1e-12, precision + recall))
    return {
        "threshold": round(float(threshold), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "far": round(far, 4),
        "frr": round(frr, 4),
    }


def evaluate_live(model_name: str, split: str) -> dict:
    """Run live scoring on VoxCeleb1 split and compute ROC-AUC, EER, confusion matrix, and latency."""
    groups = json.loads(SPLIT_FILE.read_text(encoding="utf-8"))
    speakers = groups[split]
    enrollment, probes = make_trials(DATASET_PATH, speakers, seed=42)

    if model_name == "resemblyzer":
        extractor = extract_embedding
    elif model_name == "cnn":
        cnn = VoiceEmbeddingCNN()
        cnn.load_state_dict(torch.load(Path("ml/model_weights.pth"), map_location="cpu", weights_only=True))
        extractor = partial(extract_embedding_cnn, model=cnn.eval())
    elif model_name == "hybrid":
        hyb = HybridVoiceEmbeddingNet()
        hyb.load_state_dict(torch.load(Path("ml/hybrid_model_weights.pth"), map_location="cpu", weights_only=True))
        extractor = partial(extract_embedding_hybrid, model=hyb.eval())
    else:
        raise ValueError(f"Unknown model: {model_name}")

    t0 = time.perf_counter()
    labels, scores = score_trials(extractor, enrollment, probes)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    total_utts = sum(len(v) for v in enrollment.values()) + sum(len(v) for v in probes.values())

    auc = float(roc_auc_score(labels, scores))
    fpr, tpr, thresholds = roc_curve(labels, scores)
    fnr = 1.0 - tpr
    eer_idx = int(np.argmin(np.abs(fpr - fnr)))
    eer = float((fpr[eer_idx] + fnr[eer_idx]) / 2.0)

    valid = np.flatnonzero(fpr <= 0.01)
    cal_idx = int(valid[-1]) if len(valid) else 0

    return {
        "model": model_name,
        "split": split,
        "roc_auc": round(auc, 4),
        "eer": round(eer, 4),
        "avg_ms_per_utterance": round(elapsed_ms / max(1, total_utts), 2),
        "at_1pct_far": compute_classification_metrics(labels, scores, float(thresholds[cal_idx])),
        "at_eer": compute_classification_metrics(labels, scores, float(thresholds[eer_idx])),
    }


def print_matrix_table(title: str, m: dict, roc_auc: float | None = None, eer: float | None = None) -> None:
    cm = m["confusion_matrix"]
    print(f"\n=== {title} (threshold={m['threshold']}) ===")
    if roc_auc is not None:
        print(f"ROC-AUC: {roc_auc:.4f}" + (f" | EER: {eer * 100:.2f}%" if eer is not None else ""))
    print("Confusion Matrix:")
    print(f"  Actual Impostor (0) -> TN={cm['tn']:4d} | FP={cm['fp']:4d}")
    print(f"  Actual Genuine  (1) -> FN={cm['fn']:4d} | TP={cm['tp']:4d}")
    print(
        f"Accuracy: {m['accuracy'] * 100:.2f}% | Precision: {m['precision'] * 100:.2f}% | "
        f"Recall: {m['recall'] * 100:.2f}% | F1: {m['f1_score'] * 100:.2f}%"
    )
    print(f"FAR: {m['far'] * 100:.2f}% | FRR: {m['frr'] * 100:.2f}%")


def summarize_saved_reports() -> dict:
    """Load saved evaluation JSONs and display confusion matrices & metrics."""
    ml_dir = Path(__file__).resolve().parent / "ml"
    summary = {}

    for split_name, fname in [("development", "login_development.json"), ("test", "login_test.json")]:
        p = ml_dir / fname
        if not p.is_file():
            continue
        data = json.loads(p.read_text(encoding="utf-8"))
        for model_key in ("resemblyzer", "cnn"):
            entry = data.get("models", {}).get(model_key)
            if not entry or "calibrated" not in entry:
                continue
            cal = entry["calibrated"]
            tn, fp, fn, tp = cal["true_rejects"], cal["false_accepts"], cal["false_rejects"], cal["true_accepts"]
            m = {
                "threshold": round(float(cal["threshold"]), 4),
                "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
                "accuracy": round(float(cal["accuracy"]), 4),
                "precision": round(float(cal["precision"]), 4),
                "recall": round(float(cal["recall"]), 4),
                "f1_score": round(float(cal["f1"]), 4),
                "far": round(float(cal["false_accept_rate"]), 4),
                "frr": round(float(cal["false_reject_rate"]), 4),
            }
            print_matrix_table(f"{model_key} ({split_name})", m, roc_auc=entry.get("roc_auc"))
            summary[f"{model_key}_{split_name}"] = m

    hyb_path = ml_dir / "hybrid_evaluation.json"
    if hyb_path.is_file():
        hyb = json.loads(hyb_path.read_text(encoding="utf-8"))
        for split_name in ("development", "test"):
            entry = hyb.get(split_name)
            if not entry:
                continue
            cal = entry["calibrated_1pct_far"]
            m = {
                "threshold": cal["threshold"],
                "confusion_matrix": {
                    "tn": cal["true_rejects"],
                    "fp": cal["false_accepts"],
                    "fn": cal["false_rejects"],
                    "tp": cal["true_accepts"],
                },
                "accuracy": cal["accuracy"],
                "precision": cal["precision"],
                "recall": cal["recall"],
                "f1_score": cal["f1"],
                "far": cal["far"],
                "frr": cal["frr"],
            }
            print_matrix_table(f"hybrid ({split_name})", m, roc_auc=entry.get("roc_auc"), eer=entry.get("eer"))
            summary[f"hybrid_{split_name}"] = m

    return summary


def main():
    parser = argparse.ArgumentParser(description="Evaluate voice authentication metrics and confusion matrices.")
    parser.add_argument("--from-json", action="store_true", help="Summarize saved ml/*.json reports without re-running WAVs.")
    parser.add_argument("--model", choices=["resemblyzer", "cnn", "hybrid", "all"], default="hybrid")
    parser.add_argument("--split", choices=["development", "test"], default="test")
    parser.add_argument("--output", type=Path, default=Path("ml/metrics_report.json"))
    args = parser.parse_args()

    if args.from_json:
        report = summarize_saved_reports()
    else:
        models = ["resemblyzer", "cnn", "hybrid"] if args.model == "all" else [args.model]
        report = {}
        for m in models:
            res = evaluate_live(m, args.split)
            print_matrix_table(f"{m} ({args.split})", res["at_1pct_far"], roc_auc=res["roc_auc"], eer=res["eer"])
            print(f"Avg Latency: {res['avg_ms_per_utterance']} ms/utterance")
            report[m] = res

    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved metrics report to {args.output}")


if __name__ == "__main__":
    main()

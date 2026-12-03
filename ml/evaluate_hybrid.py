"""
Evaluate HybridVoiceEmbeddingNet (CNN + BiGRU + Attentive Pooling) on VoxCeleb1
development and held-out test splits, computing ROC-AUC, EER, FAR, FRR,
accuracy, precision, recall, F1, confusion matrix, and inference latency.
"""

import json
import time
from functools import partial
from pathlib import Path

import numpy as np
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve
import torch

from ml.evaluate_login import make_trials, score_trials
from ml.hybrid_model import HybridVoiceEmbeddingNet, extract_embedding_hybrid
from ml.speaker_splits import DATASET_PATH, SPLIT_FILE


def _compute_metrics(labels: list[int], scores: list[float], threshold: float) -> dict:
    y_true = np.asarray(labels, dtype=int)
    y_score = np.asarray(scores, dtype=float)
    y_pred = (y_score >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    far = float(fp / max(1, fp + tn))
    frr = float(fn / max(1, fn + tp))
    acc = float((tp + tn) / max(1, len(y_true)))
    prec = float(tp / max(1, tp + fp))
    rec = float(tp / max(1, tp + fn))
    f1 = float(2 * prec * rec / max(1e-12, prec + rec))
    return {
        "threshold": round(float(threshold), 4),
        "true_accepts": int(tp),
        "false_accepts": int(fp),
        "true_rejects": int(tn),
        "false_rejects": int(fn),
        "far": round(far, 4),
        "frr": round(frr, 4),
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
    }


def _evaluate_split(extractor, speakers: list[str], calibrated_threshold: float | None = None) -> dict:
    enrollment, probes = make_trials(DATASET_PATH, speakers, seed=42)
    t0 = time.perf_counter()
    labels, scores = score_trials(extractor, enrollment, probes)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    total_utts = sum(len(v) for v in enrollment.values()) + sum(len(v) for v in probes.values())

    auc = float(roc_auc_score(labels, scores))
    fpr, tpr, thresholds = roc_curve(labels, scores)
    fnr = 1.0 - tpr
    eer_idx = int(np.argmin(np.abs(fpr - fnr)))
    eer = float((fpr[eer_idx] + fnr[eer_idx]) / 2.0)

    if calibrated_threshold is None:
        valid = np.flatnonzero(fpr <= 0.01)
        idx = int(valid[-1]) if len(valid) else 0
        calibrated_threshold = float(thresholds[idx])

    return {
        "roc_auc": round(auc, 4),
        "eer": round(eer, 4),
        "eer_threshold": round(float(thresholds[eer_idx]), 4),
        "calibrated_1pct_far": _compute_metrics(labels, scores, calibrated_threshold),
        "at_eer_threshold": _compute_metrics(labels, scores, float(thresholds[eer_idx])),
        "avg_ms_per_utterance": round(elapsed_ms / max(1, total_utts), 2),
        "genuine_trials": int(sum(labels)),
        "impostor_trials": int(len(labels) - sum(labels)),
    }


def main():
    weights_path = Path(__file__).with_name("hybrid_model_weights.pth")
    model = HybridVoiceEmbeddingNet()
    model.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
    model.eval()
    extractor = partial(extract_embedding_hybrid, model=model)

    groups = json.loads(SPLIT_FILE.read_text(encoding="utf-8"))
    dev_res = _evaluate_split(extractor, groups["development"])
    cal_thresh = dev_res["calibrated_1pct_far"]["threshold"]
    test_res = _evaluate_split(extractor, groups["test"], calibrated_threshold=cal_thresh)

    report = {
        "model": "HybridVoiceEmbeddingNet (CNN + BiGRU + AttentiveStatsPooling)",
        "features": ["MFCC (40) + delta + delta2", "log F0 pitch (YIN)", "delta F0", "spectral centroid", "spectral bandwidth", "spectral rolloff", "zero-crossing rate", "RMS energy"],
        "weights_file": weights_path.name,
        "development": dev_res,
        "test": test_res,
    }
    out_path = Path(__file__).with_name("hybrid_evaluation.json")
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote {out_path}")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

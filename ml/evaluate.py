"""
Evaluation and model comparison module for Voice-Based Authentication System.
Implements:
- Task 18: Equal Error Rate (EER), FAR/FRR threshold sweep, Accuracy, Precision,
  Recall, F1-score, Confusion Matrix, AUC-ROC, and Matplotlib evaluation plots.
- Task 19: Side-by-side comparison of Custom VoiceEmbeddingCNN vs Pretrained
  SpeechBrain ECAPA-TDNN (plus optional Resemblyzer reference) on the same
  evaluation dataset and pairwise trial protocol.
"""

import os
import sys
import json
import time
import glob
import argparse
from datetime import datetime, timezone

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    roc_curve,
    roc_auc_score,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)
from scipy.optimize import brentq
from scipy.interpolate import interp1d

from ml.model import (
    extract_embedding,
    extract_embedding_cnn,
    extract_embedding_ecapa,
    get_models_status,
)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
PLOTS_DIR = os.path.join(RESULTS_DIR, "plots")
EVAL_RESULTS_PATH = os.path.join(RESULTS_DIR, "evaluation_results.json")
COMPARISON_RESULTS_PATH = os.path.join(RESULTS_DIR, "comparison_results.json")

MAX_SPEAKERS = 20
SAMPLES_PER_SPEAKER = 6


def resolve_dataset_path(explicit_path: str | None = None) -> tuple[str, str]:
    """
    Resolve an evaluation dataset directory on disk and return (path, dataset_label).
    Checks explicit CLI/env path, VoxCeleb1 default paths, and OpenSLR Mini-LibriSpeech.
    """
    candidates = []
    if explicit_path:
        candidates.append((explicit_path, os.path.basename(os.path.normpath(explicit_path))))

    env_path = os.environ.get("EVAL_DATASET_PATH", "").strip()
    if env_path:
        candidates.append((env_path, os.path.basename(os.path.normpath(env_path))))

    candidates.extend([
        (r"D:\vox1_test_wav\wav", "VoxCeleb1 Test (D:\\vox1_test_wav\\wav)"),
        (r"D:\vox1_test_wav", "VoxCeleb1 Test (D:\\vox1_test_wav)"),
        (os.path.join(PROJECT_ROOT, "data", "vox1_test_wav", "wav"), "VoxCeleb1 Test (data/vox1_test_wav)"),
        (os.path.join(PROJECT_ROOT, "data", "vox1_test_wav"), "VoxCeleb1 Test (data/vox1_test_wav)"),
        (
            os.path.join(PROJECT_ROOT, "data", "eval_dataset", "LibriSpeech", "dev-clean-2"),
            "OpenSLR Mini-LibriSpeech (dev-clean-2)",
        ),
        (os.path.join(PROJECT_ROOT, "data", "eval_dataset"), "Local Evaluation Dataset (data/eval_dataset)"),
    ])

    for path, label in candidates:
        if path and os.path.isdir(path):
            subdirs = [d for d in os.listdir(path) if os.path.isdir(os.path.join(path, d))]
            if subdirs:
                return path, label

    raise FileNotFoundError(
        "No speaker evaluation dataset found. Place VoxCeleb1 at D:\\vox1_test_wav\\wav, "
        "set EVAL_DATASET_PATH, or run `python -m ml.download_dataset` to download "
        "OpenSLR Mini-LibriSpeech (dev-clean-2) into data/eval_dataset/."
    )


def collect_speaker_files(
    dataset_path: str,
    max_speakers: int = MAX_SPEAKERS,
    samples_per_speaker: int = SAMPLES_PER_SPEAKER,
) -> tuple[list[tuple[str, int]], int]:
    """Gather up to `samples_per_speaker` audio files (.wav/.flac) per speaker."""
    speaker_dirs = sorted(
        d for d in os.listdir(dataset_path)
        if os.path.isdir(os.path.join(dataset_path, d))
    )

    file_items: list[tuple[str, int]] = []
    valid_speaker_count = 0

    for spk_id in speaker_dirs:
        if valid_speaker_count >= max_speakers:
            break
        spk_path = os.path.join(dataset_path, spk_id)
        wavs = glob.glob(os.path.join(spk_path, "**", "*.wav"), recursive=True)
        flacs = glob.glob(os.path.join(spk_path, "**", "*.flac"), recursive=True)
        audio_files = sorted(wavs + flacs)
        if len(audio_files) < 2:
            continue
        selected = audio_files[:samples_per_speaker]
        spk_idx = valid_speaker_count
        for path in selected:
            file_items.append((path, spk_idx))
        valid_speaker_count += 1

    if valid_speaker_count < 2 or len(file_items) < 4:
        raise ValueError(
            f"Dataset at '{dataset_path}' does not have enough speakers/utterances "
            f"(found {valid_speaker_count} speakers, {len(file_items)} files)."
        )

    return file_items, valid_speaker_count


def compute_eer(y_true: np.ndarray, y_scores: np.ndarray) -> tuple[float, float, float, np.ndarray, np.ndarray]:
    """
    Compute Equal Error Rate (EER), EER decision threshold, AUC-ROC, and ROC arrays.
    """
    fpr, tpr, thresholds = roc_curve(y_true, y_scores, pos_label=1)
    fnr = 1.0 - tpr

    diff = np.abs(fpr - fnr)
    best_idx = int(np.argmin(diff))
    eer_approx = float((fpr[best_idx] + fnr[best_idx]) / 2.0)
    thresh_approx = float(thresholds[best_idx])

    try:
        interp_tpr = interp1d(fpr, tpr)
        eer_exact = float(brentq(lambda x: 1.0 - x - interp_tpr(x), 0.0, 1.0))
        interp_thresh = interp1d(fpr, thresholds, bounds_error=False, fill_value="extrapolate")
        eer_threshold = float(interp_thresh(eer_exact))
        if not np.isfinite(eer_threshold):
            eer_threshold = thresh_approx
        eer = eer_exact
    except Exception:
        eer = eer_approx
        eer_threshold = thresh_approx

    auc = float(roc_auc_score(y_true, y_scores))
    return eer, eer_threshold, auc, fpr, tpr


def compute_threshold_sweep(
    y_true: np.ndarray,
    y_scores: np.ndarray,
    num_thresholds: int = 150,
) -> dict:
    """
    Evaluate FAR and FRR across multiple decision thresholds.
    Returns threshold values and corresponding FAR/FRR arrays.
    """
    low = float(min(-0.2, np.min(y_scores) - 0.02))
    high = float(max(1.0, np.max(y_scores) + 0.02))
    thresholds = np.linspace(low, high, num_thresholds)

    genuine_mask = y_true == 1
    impostor_mask = y_true == 0
    n_genuine = max(1, int(np.sum(genuine_mask)))
    n_impostor = max(1, int(np.sum(impostor_mask)))

    far_list = []
    frr_list = []
    for t in thresholds:
        false_accepts = int(np.sum(y_scores[impostor_mask] >= t))
        false_rejects = int(np.sum(y_scores[genuine_mask] < t))
        far_list.append(round(false_accepts / n_impostor, 6))
        frr_list.append(round(false_rejects / n_genuine, 6))

    return {
        "thresholds": [round(float(t), 4) for t in thresholds],
        "far": far_list,
        "frr": frr_list,
    }


def evaluate_model_on_files(
    extractor_fn,
    model_key: str,
    model_name: str,
    embedding_dim: int,
    file_items: list[tuple[str, int]],
) -> dict:
    """
    Extract speaker embeddings on `file_items` and compute all biometric verification metrics.
    """
    print(f"\nEvaluating: {model_name} ({len(file_items)} utterances)...")
    embeddings = []
    speaker_labels = []
    failed_files = 0
    t0 = time.perf_counter()

    for idx, (audio_path, spk_idx) in enumerate(file_items):
        try:
            emb = extractor_fn(audio_path)
            emb = np.asarray(emb, dtype=np.float32).flatten()
            norm = np.linalg.norm(emb)
            if norm > 1e-6:
                emb = emb / norm
            embeddings.append(emb)
            speaker_labels.append(spk_idx)
        except Exception as e:
            failed_files += 1
            print(f"  [Warn] Skipped {audio_path}: {e}")

        if (idx + 1) % 30 == 0 or (idx + 1) == len(file_items):
            elapsed = time.perf_counter() - t0
            print(f"  [{model_key}] Processed {idx + 1}/{len(file_items)} files ({elapsed:.2f}s)")

    extract_time = time.perf_counter() - t0
    if len(embeddings) < 4:
        raise RuntimeError(f"Too few valid embeddings extracted for {model_name}: {len(embeddings)}")

    emb_matrix = np.vstack(embeddings).astype(np.float32)
    labels_arr = np.asarray(speaker_labels, dtype=np.int64)

    sim_matrix = np.dot(emb_matrix, emb_matrix.T)
    n = len(labels_arr)

    y_true_list = []
    y_scores_list = []
    for i in range(n):
        for j in range(i + 1, n):
            y_true_list.append(int(labels_arr[i] == labels_arr[j]))
            y_scores_list.append(float(np.clip(sim_matrix[i, j], -1.0, 1.0)))

    y_true = np.asarray(y_true_list, dtype=np.int32)
    y_scores = np.asarray(y_scores_list, dtype=np.float32)

    genuine_scores = y_scores[y_true == 1]
    impostor_scores = y_scores[y_true == 0]

    eer, eer_threshold, auc, fpr, tpr = compute_eer(y_true, y_scores)
    sweep = compute_threshold_sweep(y_true, y_scores)

    # Metrics at optimal EER threshold
    y_pred = (y_scores >= eer_threshold).astype(np.int32)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = [int(v) for v in cm.ravel()]

    far_at_opt = fp / max(1, (fp + tn))
    frr_at_opt = fn / max(1, (fn + tp))
    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))

    processed_count = len(embeddings)
    return {
        "model_key": model_key,
        "model_name": model_name,
        "embedding_dim": embedding_dim,
        "processed_files": processed_count,
        "failed_files": failed_files,
        "total_pairs": int(len(y_true)),
        "genuine_pairs": int(np.sum(y_true == 1)),
        "impostor_pairs": int(np.sum(y_true == 0)),
        "eer": round(eer, 6),
        "eer_percent": round(eer * 100.0, 2),
        "eer_threshold": round(eer_threshold, 4),
        "auc_roc": round(auc, 4),
        "accuracy": round(acc * 100.0, 2),
        "precision": round(prec * 100.0, 2),
        "recall": round(rec * 100.0, 2),
        "f1_score": round(f1 * 100.0, 2),
        "far_percent": round(far_at_opt * 100.0, 2),
        "frr_percent": round(frr_at_opt * 100.0, 2),
        "confusion_matrix": {
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
            "matrix": [[tn, fp], [fn, tp]],
        },
        "mean_genuine": round(float(np.mean(genuine_scores)), 4),
        "std_genuine": round(float(np.std(genuine_scores)), 4),
        "mean_impostor": round(float(np.mean(impostor_scores)), 4),
        "std_impostor": round(float(np.std(impostor_scores)), 4),
        "separation_margin": round(float(np.mean(genuine_scores) - np.mean(impostor_scores)), 4),
        "total_extract_time_sec": round(extract_time, 3),
        "ms_per_sample": round((extract_time / max(1, processed_count)) * 1000.0, 2),
        "threshold_sweep": sweep,
        "roc": {
            "fpr": [round(float(v), 5) for v in fpr[:: max(1, len(fpr) // 200)]],
            "tpr": [round(float(v), 5) for v in tpr[:: max(1, len(tpr) // 200)]],
        },
    }


def _style_dark_axis(ax, fig):
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#090d16")
    ax.tick_params(colors="#cbd5e1", labelsize=9)
    ax.xaxis.label.set_color("#e2e8f0")
    ax.yaxis.label.set_color("#e2e8f0")
    ax.title.set_color("#f8fafc")
    ax.title.set_fontsize(10.5)
    for spine in ax.spines.values():
        spine.set_color("#334155")
    ax.grid(True, linestyle="--", alpha=0.25, color="#64748b")


def generate_eer_plots(result: dict, output_dir: str = PLOTS_DIR) -> dict[str, str]:
    """Generate the 5 Task 18 Matplotlib evaluation plots and return filename map."""
    os.makedirs(output_dir, exist_ok=True)
    sweep = result["threshold_sweep"]
    thresholds = np.asarray(sweep["thresholds"], dtype=np.float32)
    far = np.asarray(sweep["far"], dtype=np.float32) * 100.0
    frr = np.asarray(sweep["frr"], dtype=np.float32) * 100.0
    eer_thresh = result["eer_threshold"]
    eer_pct = result["eer_percent"]
    model_name = result["model_name"]

    plots = {}

    # 1. FAR vs Threshold
    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=130)
    _style_dark_axis(ax, fig)
    ax.plot(thresholds, far, color="#ef4444", linewidth=2.2, label="FAR (%)")
    ax.axvline(eer_thresh, color="#38bdf8", linestyle="--", linewidth=1.4, label=f"EER Threshold ({eer_thresh:.4f})")
    ax.set_title(f"FAR vs Threshold — {model_name}", fontsize=10.5)
    ax.set_xlabel("Cosine Similarity Threshold")
    ax.set_ylabel("False Acceptance Rate (%)")
    ax.legend(facecolor="#1e293b", edgecolor="#334155", labelcolor="#f8fafc")
    fig.tight_layout()
    p1 = "far_vs_threshold.png"
    fig.savefig(os.path.join(output_dir, p1))
    plt.close(fig)
    plots["far_vs_threshold"] = p1

    # 2. FRR vs Threshold
    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=130)
    _style_dark_axis(ax, fig)
    ax.plot(thresholds, frr, color="#10b981", linewidth=2.2, label="FRR (%)")
    ax.axvline(eer_thresh, color="#38bdf8", linestyle="--", linewidth=1.4, label=f"EER Threshold ({eer_thresh:.4f})")
    ax.set_title(f"FRR vs Threshold — {model_name}", fontsize=10.5)
    ax.set_xlabel("Cosine Similarity Threshold")
    ax.set_ylabel("False Rejection Rate (%)")
    ax.legend(facecolor="#1e293b", edgecolor="#334155", labelcolor="#f8fafc")
    fig.tight_layout()
    p2 = "frr_vs_threshold.png"
    fig.savefig(os.path.join(output_dir, p2))
    plt.close(fig)
    plots["frr_vs_threshold"] = p2

    # 3. FAR vs FRR (Intersection = EER)
    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=130)
    _style_dark_axis(ax, fig)
    ax.plot(thresholds, far, color="#ef4444", linewidth=2.2, label="FAR (%)")
    ax.plot(thresholds, frr, color="#10b981", linewidth=2.2, label="FRR (%)")
    ax.scatter([eer_thresh], [eer_pct], color="#facc15", zorder=5, s=60, label=f"EER = {eer_pct:.2f}% @ {eer_thresh:.4f}")
    ax.axvline(eer_thresh, color="#facc15", linestyle=":", linewidth=1.2)
    ax.set_title(f"FAR vs FRR (EER) — {model_name}", fontsize=10.5)
    ax.set_xlabel("Cosine Similarity Threshold")
    ax.set_ylabel("Error Rate (%)")
    ax.legend(facecolor="#1e293b", edgecolor="#334155", labelcolor="#f8fafc")
    fig.tight_layout()
    p3 = "far_vs_frr.png"
    fig.savefig(os.path.join(output_dir, p3))
    plt.close(fig)
    plots["far_vs_frr"] = p3

    # 4. Confusion Matrix
    cm = np.array(result["confusion_matrix"]["matrix"])
    fig, ax = plt.subplots(figsize=(5.4, 4.4), dpi=130)
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#090d16")
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Predicted Impostor", "Predicted Genuine"], color="#e2e8f0")
    ax.set_yticklabels(["Actual Impostor", "Actual Genuine"], color="#e2e8f0")
    ax.set_title(f"Confusion Matrix (@ Threshold {eer_thresh:.4f})", color="#f8fafc")
    thresh_color = cm.max() / 2.0
    labels = [["TN", "FP"], ["FN", "TP"]]
    for i in range(2):
        for j in range(2):
            color = "#0f172a" if cm[i, j] > thresh_color else "#f8fafc"
            ax.text(j, i, f"{labels[i][j]}\n{cm[i, j]}", ha="center", va="center", color=color, fontsize=11, fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    p4 = "confusion_matrix.png"
    fig.savefig(os.path.join(output_dir, p4))
    plt.close(fig)
    plots["confusion_matrix"] = p4

    # 5. ROC Curve
    fpr = np.asarray(result["roc"]["fpr"], dtype=np.float32)
    tpr = np.asarray(result["roc"]["tpr"], dtype=np.float32)
    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=130)
    _style_dark_axis(ax, fig)
    ax.plot(fpr, tpr, color="#6366f1", linewidth=2.4, label=f"ROC (AUC = {result['auc_roc']:.4f})")
    ax.plot([0, 1], [0, 1], color="#64748b", linestyle="--", linewidth=1.2, label="Random Chance")
    ax.set_title(f"ROC Curve — {model_name}")
    ax.set_xlabel("False Positive Rate (FAR)")
    ax.set_ylabel("True Positive Rate (1 - FRR)")
    ax.legend(loc="lower right", facecolor="#1e293b", edgecolor="#334155", labelcolor="#f8fafc")
    fig.tight_layout()
    p5 = "roc_curve.png"
    fig.savefig(os.path.join(output_dir, p5))
    plt.close(fig)
    plots["roc_curve"] = p5

    return plots


def generate_comparison_plots(cnn_res: dict, ecapa_res: dict, output_dir: str = PLOTS_DIR) -> dict[str, str]:
    """Generate side-by-side CNN vs ECAPA-TDNN Matplotlib comparison charts."""
    os.makedirs(output_dir, exist_ok=True)
    plots = {}
    names = ["Custom CNN", "ECAPA-TDNN"]
    colors = ["#818cf8", "#10b981"]

    # 1. EER Comparison Bar Chart
    fig, ax = plt.subplots(figsize=(6.0, 4.0), dpi=130)
    _style_dark_axis(ax, fig)
    vals = [cnn_res["eer_percent"], ecapa_res["eer_percent"]]
    bars = ax.bar(names, vals, color=colors, width=0.48)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v + max(vals) * 0.03, f"{v:.2f}%", ha="center", color="#f8fafc", fontweight="bold")
    ax.set_ylim(0, max(vals) * 1.22 + 1)
    ax.set_title("Equal Error Rate (EER %) — Lower is Better")
    ax.set_ylabel("EER (%)")
    fig.tight_layout()
    p1 = "comparison_eer.png"
    fig.savefig(os.path.join(output_dir, p1))
    plt.close(fig)
    plots["comparison_eer"] = p1

    # 2. FAR / FRR / Accuracy / F1 Comparison
    fig, ax = plt.subplots(figsize=(7.0, 4.2), dpi=130)
    _style_dark_axis(ax, fig)
    metric_labels = ["Accuracy", "Precision", "Recall", "F1-Score", "FAR", "FRR"]
    cnn_vals = [cnn_res["accuracy"], cnn_res["precision"], cnn_res["recall"], cnn_res["f1_score"], cnn_res["far_percent"], cnn_res["frr_percent"]]
    ecapa_vals = [ecapa_res["accuracy"], ecapa_res["precision"], ecapa_res["recall"], ecapa_res["f1_score"], ecapa_res["far_percent"], ecapa_res["frr_percent"]]
    x = np.arange(len(metric_labels))
    width = 0.36
    ax.bar(x - width / 2, cnn_vals, width, label="Custom CNN", color="#818cf8")
    ax.bar(x + width / 2, ecapa_vals, width, label="ECAPA-TDNN", color="#10b981")
    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels)
    ax.set_ylim(0, 112)
    ax.set_title("Classification & Error Metrics Comparison (%)")
    ax.set_ylabel("Percentage (%)")
    ax.legend(facecolor="#1e293b", edgecolor="#334155", labelcolor="#f8fafc")
    fig.tight_layout()
    p2 = "comparison_far_frr.png"
    fig.savefig(os.path.join(output_dir, p2))
    plt.close(fig)
    plots["comparison_far_frr"] = p2

    # 3. Inference Time Comparison
    fig, ax = plt.subplots(figsize=(6.0, 4.0), dpi=130)
    _style_dark_axis(ax, fig)
    times = [cnn_res["ms_per_sample"], ecapa_res["ms_per_sample"]]
    bars = ax.bar(names, times, color=["#38bdf8", "#f59e0b"], width=0.48)
    for bar, v in zip(bars, times):
        ax.text(bar.get_x() + bar.get_width() / 2, v + max(times) * 0.03, f"{v:.1f} ms", ha="center", color="#f8fafc", fontweight="bold")
    ax.set_ylim(0, max(times) * 1.25 + 1)
    ax.set_title("Average Inference Time per Utterance (CPU)")
    ax.set_ylabel("Latency (ms / sample)")
    fig.tight_layout()
    p3 = "comparison_inference_time.png"
    fig.savefig(os.path.join(output_dir, p3))
    plt.close(fig)
    plots["comparison_inference_time"] = p3

    # 4. ROC Overlay Comparison
    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=130)
    _style_dark_axis(ax, fig)
    ax.plot(cnn_res["roc"]["fpr"], cnn_res["roc"]["tpr"], color="#818cf8", linewidth=2.2, label=f"Custom CNN (AUC = {cnn_res['auc_roc']:.4f})")
    ax.plot(ecapa_res["roc"]["fpr"], ecapa_res["roc"]["tpr"], color="#10b981", linewidth=2.2, label=f"ECAPA-TDNN (AUC = {ecapa_res['auc_roc']:.4f})")
    ax.plot([0, 1], [0, 1], color="#64748b", linestyle="--", linewidth=1.2)
    ax.set_title("ROC Curve Comparison: Custom CNN vs ECAPA-TDNN")
    ax.set_xlabel("False Positive Rate (FAR)")
    ax.set_ylabel("True Positive Rate (1 - FRR)")
    ax.legend(loc="lower right", facecolor="#1e293b", edgecolor="#334155", labelcolor="#f8fafc")
    fig.tight_layout()
    p4 = "comparison_roc.png"
    fig.savefig(os.path.join(output_dir, p4))
    plt.close(fig)
    plots["comparison_roc"] = p4

    return plots


def run_full_evaluation_and_comparison(
    dataset_path: str | None = None,
    max_speakers: int = MAX_SPEAKERS,
    samples_per_speaker: int = SAMPLES_PER_SPEAKER,
    primary_eer_model: str = "ecapa",
    include_resemblyzer: bool = False,
) -> tuple[dict, dict]:
    """
    Execute Task 18 EER evaluation and Task 19 CNN vs ECAPA-TDNN comparison on the
    exact same evaluation dataset and save results + Matplotlib plots into results/.
    """
    resolved_path, dataset_label = resolve_dataset_path(dataset_path)
    file_items, actual_speakers = collect_speaker_files(
        resolved_path,
        max_speakers=max_speakers,
        samples_per_speaker=samples_per_speaker,
    )
    models_status = get_models_status()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(PLOTS_DIR, exist_ok=True)

    # Evaluate Custom CNN
    cnn_result = evaluate_model_on_files(
        extract_embedding_cnn,
        model_key="cnn",
        model_name="VoiceEmbeddingCNN (Custom PyTorch)",
        embedding_dim=128,
        file_items=file_items,
    )

    # Evaluate Pretrained ECAPA-TDNN
    ecapa_result = evaluate_model_on_files(
        extract_embedding_ecapa,
        model_key="ecapa_tdnn",
        model_name="ECAPA-TDNN (SpeechBrain VoxCeleb)",
        embedding_dim=192,
        file_items=file_items,
    )

    extra_models = {}
    if include_resemblyzer:
        extra_models["resemblyzer"] = evaluate_model_on_files(
            extract_embedding,
            model_key="resemblyzer",
            model_name="Resemblyzer (Pretrained d-vector)",
            embedding_dim=256,
            file_items=file_items,
        )

    # Task 18 EER primary evaluation payload (defaults to ECAPA-TDNN or CNN)
    primary_result = ecapa_result if primary_eer_model == "ecapa" else cnn_result
    eer_plots = generate_eer_plots(primary_result, output_dir=PLOTS_DIR)

    timestamp = datetime.now(timezone.utc).isoformat()
    protocol_info = {
        "dataset_label": dataset_label,
        "dataset_path": resolved_path,
        "speakers_evaluated": actual_speakers,
        "utterances_evaluated": len(file_items),
        "samples_per_speaker_cap": samples_per_speaker,
        "total_trials": primary_result["total_pairs"],
        "genuine_trials": primary_result["genuine_pairs"],
        "impostor_trials": primary_result["impostor_pairs"],
        "similarity_metric": "Cosine Similarity (L2-normalized embeddings)",
        "evaluated_at_utc": timestamp,
    }

    eval_payload = {
        "protocol": protocol_info,
        "primary_model": primary_result,
        "all_models": {
            "cnn": cnn_result,
            "ecapa_tdnn": ecapa_result,
            **extra_models,
        },
        "models_status": models_status,
        "plots": eer_plots,
    }

    with open(EVAL_RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(eval_payload, f, indent=2)

    # Task 19 Comparison payload
    comp_plots = generate_comparison_plots(cnn_result, ecapa_result, output_dir=PLOTS_DIR)
    better_eer_model = (
        "ECAPA-TDNN (SpeechBrain VoxCeleb)"
        if ecapa_result["eer_percent"] < cnn_result["eer_percent"]
        else "VoiceEmbeddingCNN (Custom PyTorch)"
    )
    faster_model = (
        "VoiceEmbeddingCNN (Custom PyTorch)"
        if cnn_res_faster(cnn_result, ecapa_result)
        else "ECAPA-TDNN (SpeechBrain VoxCeleb)"
    )
    eer_diff = round(abs(cnn_result["eer_percent"] - ecapa_result["eer_percent"]), 2)
    summary_text = (
        f"On {protocol_info['total_trials']:,} pairwise trials across {actual_speakers} speakers "
        f"({dataset_label}), {better_eer_model} achieved the lower Equal Error Rate "
        f"({min(cnn_result['eer_percent'], ecapa_result['eer_percent']):.2f}% vs "
        f"{max(cnn_result['eer_percent'], ecapa_result['eer_percent']):.2f}%, "
        f"an absolute EER reduction of {eer_diff:.2f} percentage points). "
        f"{faster_model} achieved lower CPU inference latency "
        f"({min(cnn_result['ms_per_sample'], ecapa_result['ms_per_sample']):.1f} ms vs "
        f"{max(cnn_result['ms_per_sample'], ecapa_result['ms_per_sample']):.1f} ms per utterance)."
    )

    comparison_payload = {
        "protocol": protocol_info,
        "cnn": cnn_result,
        "ecapa_tdnn": ecapa_result,
        "models_status": models_status,
        "better_accuracy_model": better_eer_model,
        "faster_inference_model": faster_model,
        "summary": summary_text,
        "plots": comp_plots,
    }

    with open(COMPARISON_RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(comparison_payload, f, indent=2)

    print(f"\n[Saved] EER evaluation JSON -> {EVAL_RESULTS_PATH}")
    print(f"[Saved] Comparison JSON     -> {COMPARISON_RESULTS_PATH}")
    print(f"[Saved] Matplotlib plots    -> {PLOTS_DIR}")
    return eval_payload, comparison_payload


def cnn_res_faster(cnn_res: dict, ecapa_res: dict) -> bool:
    return cnn_res["ms_per_sample"] <= ecapa_res["ms_per_sample"]


def load_saved_evaluation_results() -> dict | None:
    if os.path.exists(EVAL_RESULTS_PATH):
        with open(EVAL_RESULTS_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


def load_saved_comparison_results() -> dict | None:
    if os.path.exists(COMPARISON_RESULTS_PATH):
        with open(COMPARISON_RESULTS_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


def main():
    parser = argparse.ArgumentParser(description="Evaluate speaker verification models and compute EER.")
    parser.add_argument("--dataset", type=str, default=None, help="Path to evaluation dataset directory")
    parser.add_argument("--speakers", type=int, default=MAX_SPEAKERS, help="Max speakers to evaluate")
    parser.add_argument("--samples", type=int, default=SAMPLES_PER_SPEAKER, help="Max utterances per speaker")
    parser.add_argument(
        "--primary",
        choices=["ecapa", "cnn"],
        default="ecapa",
        help="Primary model for Task 18 EER plots (default: ecapa)",
    )
    parser.add_argument(
        "--include-resemblyzer",
        action="store_true",
        help="Also benchmark Resemblyzer d-vector alongside CNN and ECAPA-TDNN",
    )
    args = parser.parse_args()

    eval_payload, comp_payload = run_full_evaluation_and_comparison(
        dataset_path=args.dataset,
        max_speakers=args.speakers,
        samples_per_speaker=args.samples,
        primary_eer_model=args.primary,
        include_resemblyzer=args.include_resemblyzer,
    )

    cnn = comp_payload["cnn"]
    ecapa = comp_payload["ecapa_tdnn"]
    print("\n" + "=" * 78)
    print("           CUSTOM CNN vs PRETRAINED ECAPA-TDNN COMPARISON")
    print("=" * 78)
    print(f"{'Metric':<30} | {'VoiceEmbeddingCNN':<20} | {'ECAPA-TDNN':<20}")
    print("-" * 78)
    print(f"{'Equal Error Rate (EER)':<30} | {cnn['eer_percent']:>18.2f}% | {ecapa['eer_percent']:>18.2f}%")
    print(f"{'Optimal Threshold':<30} | {cnn['eer_threshold']:>20.4f} | {ecapa['eer_threshold']:>20.4f}")
    print(f"{'Accuracy':<30} | {cnn['accuracy']:>18.2f}% | {ecapa['accuracy']:>18.2f}%")
    print(f"{'Precision':<30} | {cnn['precision']:>18.2f}% | {ecapa['precision']:>18.2f}%")
    print(f"{'Recall':<30} | {cnn['recall']:>18.2f}% | {ecapa['recall']:>18.2f}%")
    print(f"{'F1-Score':<30} | {cnn['f1_score']:>18.2f}% | {ecapa['f1_score']:>18.2f}%")
    print(f"{'FAR @ EER Threshold':<30} | {cnn['far_percent']:>18.2f}% | {ecapa['far_percent']:>18.2f}%")
    print(f"{'FRR @ EER Threshold':<30} | {cnn['frr_percent']:>18.2f}% | {ecapa['frr_percent']:>18.2f}%")
    print(f"{'AUC-ROC':<30} | {cnn['auc_roc']:>20.4f} | {ecapa['auc_roc']:>20.4f}")
    print(f"{'Inference Time (ms/sample)':<30} | {cnn['ms_per_sample']:>17.1f}ms | {ecapa['ms_per_sample']:>17.1f}ms")
    print("=" * 78)
    print(comp_payload["summary"])


if __name__ == "__main__":
    main()

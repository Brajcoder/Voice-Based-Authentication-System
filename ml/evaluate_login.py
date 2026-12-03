"""Calibrate three-template voice verification on the VoxCeleb development speakers."""

import argparse
from collections import defaultdict
from functools import partial
import hashlib
import json
from pathlib import Path
from random import Random

import numpy as np
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve
import torch

from ml.model import VoiceEmbeddingCNN, compute_similarity, extract_embedding, extract_embedding_cnn
from ml.preprocess import preprocess_audio
from ml.speaker_splits import DATASET_PATH, SPLIT_FILE

# Retain the historical single-pair comparator when recalibrating on development data.
LEGACY_SINGLE_PAIR_THRESHOLD = 0.6993


def make_trials(root, speakers, seed, *, suffix=".wav"):
    rng = Random(seed)
    enrollment, probes = {}, {}
    for speaker in speakers:
        by_video = defaultdict(list)
        for path in sorted((root / speaker).glob(f"*/*{suffix}"), key=lambda p: p.as_posix()):
            by_video[path.parent.name].append(path)
        eligible = sorted(video for video, files in by_video.items() if len(files) >= 3)
        if not eligible or len(by_video) < 2:
            raise ValueError(f"{speaker} needs three enrollment clips and a separate probe video")
        video = rng.choice(eligible)
        enrollment[speaker] = rng.sample(by_video[video], 3)
        probes[speaker] = [p for source, files in by_video.items() if source != video for p in files]
    return enrollment, probes


def embed(path, extractor):
    signal, sr = preprocess_audio(path.read_bytes())
    return checked_embedding(signal, sr, extractor, path)


def checked_embedding(signal, sr, extractor, path):
    vector = extractor(signal, sr=sr)
    if not np.isfinite(vector).all() or np.linalg.norm(vector) < 1e-6:
        raise ValueError(f"Invalid embedding for {path}")
    return vector


def load_extractors(checkpoint):
    cnn = VoiceEmbeddingCNN()
    cnn.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    return {"resemblyzer": extract_embedding, "cnn": partial(extract_embedding_cnn, model=cnn.eval())}


def score_trials(extractor, enrollment, probes):
    templates = {speaker: [embed(path, extractor) for path in paths]
                 for speaker, paths in enrollment.items()}
    labels, scores = [], []
    for speaker, paths in probes.items():
        for path in paths:
            vector = embed(path, extractor)
            for claim, enrolled in templates.items():
                labels.append(claim == speaker)
                scores.append(compute_similarity(enrolled, vector))
        print(f"  Scored {len(paths)} probe recordings from {speaker}", flush=True)
    return np.array(labels), np.array(scores)


def select_threshold(labels, scores, max_far):
    far, recall, thresholds = roc_curve(labels, scores, drop_intermediate=False)
    # roc_curve orders thresholds from strictest to most permissive.
    eligible = np.flatnonzero(far <= max_far)
    index = eligible[np.argmax(recall[eligible])]
    if index == 0:
        return float(np.nextafter(scores.max(), np.inf))
    return float(thresholds[index])


def metrics(labels, scores, threshold):
    tn, fp, fn, tp = map(int, confusion_matrix(labels, scores >= threshold, labels=[False, True]).ravel())
    return {
        "threshold": threshold, "true_accepts": tp, "false_accepts": fp,
        "true_rejects": tn, "false_rejects": fn,
        "false_accept_rate": fp / (fp + tn), "false_reject_rate": fn / (tp + fn),
        "accuracy": (tp + tn) / len(scores), "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn), "f1": 2 * tp / (2 * tp + fp + fn),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cnn-weights", type=Path,
                        default=Path(__file__).with_name("model_weights_speaker_split.pth"))
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("login_development.json"))
    args = parser.parse_args()
    seed, max_far = 42, 0.01
    speakers = json.loads(SPLIT_FILE.read_text(encoding="utf-8"))["development"]
    enrollment, probes = make_trials(DATASET_PATH, speakers, seed)
    extractors = load_extractors(args.cnn_weights)
    probe_count = sum(map(len, probes.values()))
    report = {
        "split": "development", "seed": seed,
        "protocol": "Enroll three clips from one video per speaker. Compare every clip from other videos with every account using maximum cosine similarity.",
        "threshold_selection": "Maximize pooled genuine acceptance subject to the empirical FAR cap. Choose the strictest threshold in a tie.",
        "max_far": max_far, "cnn_checkpoint_sha256": hashlib.sha256(args.cnn_weights.read_bytes()).hexdigest(),
        "enrollment": {s: [p.relative_to(DATASET_PATH).as_posix() for p in paths] for s, paths in enrollment.items()},
        "probe_counts": {s: len(paths) for s, paths in probes.items()},
        "genuine_trials": probe_count, "impostor_trials": probe_count * (len(speakers) - 1),
        "models": {},
    }
    for name, extractor in extractors.items():
        print(f"Evaluating {name}", flush=True)
        labels, scores = score_trials(extractor, enrollment, probes)
        threshold = select_threshold(labels, scores, max_far)
        result = {"roc_auc": float(roc_auc_score(labels, scores)), "calibrated": metrics(labels, scores, threshold)}
        if name == "resemblyzer":
            result["legacy_threshold"] = metrics(labels, scores, LEGACY_SINGLE_PAIR_THRESHOLD)
        report["models"][name] = result
        print(json.dumps(result), flush=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()

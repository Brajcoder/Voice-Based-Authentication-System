"""
Training script for Voice-Based Authentication System.

Implements deliverable 11: trains the VoiceEmbeddingCNN backbone for speaker
identification on a VoxCeleb-style directory layout, with a stratified
train/validation split, noise augmentation, best-checkpoint saving and a
configurable dataset path (CLI flag or environment variable).
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ml.audio_utils import ensure_1d, pad_or_truncate_frames
from ml.dataset import VoxCelebDataset
from ml.features import extract_mfcc
from ml.model import CNN_EMBEDDING_DIM, build_model

# Immediate unbuffered output in terminals / CI logs.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)


# ----------------- Defaults (overridable via CLI / environment) -----------------
_DEFAULT_DATASET = os.environ.get("VOXCELEB_DATASET_PATH") or os.environ.get(
    "VOX_DATASET_PATH"
) or r"D:\vox1_test_wav\wav"

DATASET_PATH = _DEFAULT_DATASET
if not os.path.exists(DATASET_PATH):
    # Support archives unzipped directly, without the nested ``wav`` folder.
    alt_path = os.path.dirname(DATASET_PATH.rstrip("\\/")) or DATASET_PATH
    if os.path.isdir(alt_path):
        DATASET_PATH = alt_path

max_speakers = 35
samples_per_speaker = 80

EPOCHS = 30
LR = 0.0005
BATCH_SIZE = 16
SAMPLE_RATE = 16000
TARGET_FRAMES = 80
N_MFCC = 40
N_FFT = 1024
HOP_LENGTH = 512
MAX_DURATION_SECONDS = 2.5
VAL_FRACTION = 0.15
SEED = 42
# -------------------------------------------------------------------------------


def load_feature_from_wav(
    file_path: str,
    sr: int = SAMPLE_RATE,
    target_frames: int = TARGET_FRAMES,
    n_fft: int = N_FFT,
    hop_length: int = HOP_LENGTH,
) -> np.ndarray:
    """Read audio and extract a ``(3, 40, target_frames)`` MFCC tensor.

    The first 2.5 seconds are used for a standardized, fast representation.
    Feature extraction reuses the same code path as inference (deliverable 9).
    """
    stop = int(MAX_DURATION_SECONDS * sr)
    try:
        import soundfile as sf

        data, orig_sr = sf.read(file_path, stop=stop, dtype="float32")
    except Exception:
        import librosa

        data, orig_sr = librosa.load(file_path, sr=sr, duration=MAX_DURATION_SECONDS, mono=True)

    data = np.asarray(data)
    if data.ndim > 1:
        data = np.mean(data, axis=1)
    signal = ensure_1d(data, str(file_path))

    if orig_sr != sr:
        import librosa

        signal = librosa.resample(signal, orig_sr=orig_sr, target_sr=sr)
    if signal.size < 1024:
        signal = np.pad(signal, (0, 1024 - signal.size), mode="constant")

    feat = extract_mfcc(
        signal,
        sr=sr,
        n_mfcc=N_MFCC,
        n_fft=n_fft,
        hop_length=hop_length,
        include_deltas=True,
    )
    tensor = np.stack(
        [feat[:N_MFCC], feat[N_MFCC : 2 * N_MFCC], feat[2 * N_MFCC : 3 * N_MFCC]],
        axis=0,
    )
    return pad_or_truncate_frames(tensor, target_frames, axis=-1).astype(np.float32)


class SpeakerClassifier(nn.Module):
    """Classification head wrapping the ``VoiceEmbeddingCNN`` backbone."""

    def __init__(self, backbone, num_classes: int):
        super().__init__()
        self.backbone = backbone
        self.drop = nn.Dropout(0.3)
        self.classifier = nn.Linear(CNN_EMBEDDING_DIM, num_classes)

    def forward(self, x):
        emb = self.backbone(x)
        return self.classifier(self.drop(emb)), emb


def discover_speakers(dataset_path: str, max_spk: int, max_samples: int) -> dict[str, list[str]]:
    """Find speaker directories and their wav files."""
    path = Path(dataset_path)
    if not path.is_dir():
        raise FileNotFoundError(f"Dataset path not found: {dataset_path}")

    speakers = sorted(d for d in path.iterdir() if d.is_dir())
    if not speakers:
        raise ValueError(f"No speaker directories found under {dataset_path}.")

    chosen: dict[str, list[str]] = {}
    for speaker_dir in speakers[:max_spk]:
        files = sorted(glob.glob(str(speaker_dir / "**" / "*.wav"), recursive=True))
        if files:
            chosen[speaker_dir.name] = files[:max_samples]

    if len(chosen) < 2:
        raise ValueError(
            f"Need at least 2 speakers with wav files, found {len(chosen)} in {dataset_path}."
        )
    return chosen


def stratified_split(
    files_by_speaker: dict[str, list[str]],
    val_fraction: float = VAL_FRACTION,
    seed: int = SEED,
) -> tuple[list[tuple[str, int]], list[tuple[str, int]]]:
    """Split files per speaker so every speaker appears in training and validation."""
    rng = random.Random(seed)
    train_items: list[tuple[str, int]] = []
    val_items: list[tuple[str, int]] = []

    for label, (speaker, files) in enumerate(sorted(files_by_speaker.items())):
        ordered = list(files)
        rng.shuffle(ordered)
        n_val = max(1, int(round(len(ordered) * val_fraction))) if len(ordered) > 1 else 0
        for index, file_path in enumerate(ordered):
            item = (file_path, label)
            if index < n_val:
                val_items.append(item)
            else:
                train_items.append(item)

    if not train_items or not val_items:
        raise ValueError("Dataset split produced an empty training or validation set.")
    return train_items, val_items


def prepare_dataset(
    dataset_path: str,
    max_spk: int,
    max_samples: int,
    target_frames: int = TARGET_FRAMES,
    seed: int = SEED,
):
    """Scan the dataset, pre-extract features and build train/val datasets."""
    print("=" * 65)
    print(f" Scanning dataset from: {dataset_path}")
    print(f" Max speakers: {max_spk} | max samples/speaker: {max_samples}")
    print("=" * 65)

    files_by_speaker = discover_speakers(dataset_path, max_spk, max_samples)
    num_classes = len(files_by_speaker)
    train_items, val_items = stratified_split(files_by_speaker, seed=seed)
    all_items = train_items + val_items

    total = len(all_items)
    print(f" Found {len(files_by_speaker)} speakers / {total} wav files.")
    print(" Pre-extracting MFCC features into memory...")

    features: list[np.ndarray] = []
    labels: list[int] = []
    t0 = time.time()
    failures = 0
    for index, (file_path, label) in enumerate(all_items):
        try:
            features.append(
                load_feature_from_wav(file_path, target_frames=target_frames)
            )
            labels.append(label)
        except Exception as exc:
            failures += 1
            if failures <= 5:
                print(f"  Skipping unreadable file {file_path}: {exc}")
        if (index + 1) % 500 == 0 or (index + 1) == total:
            elapsed = time.time() - t0
            print(f"  Processed {index + 1}/{total} files ({elapsed:.1f}s)")

    if not features:
        raise RuntimeError("No usable audio files were found in the dataset.")

    features_array = np.stack(features, axis=0).astype(np.float32)
    labels_array = np.asarray(labels, dtype=np.int64)

    # Re-split using only successfully extracted files.
    train_features: list[np.ndarray] = []
    train_labels: list[int] = []
    val_features: list[np.ndarray] = []
    val_labels: list[int] = []
    train_set = set(train_items)
    for feature, label, item in zip(features_array, labels_array, all_items):
        if item in train_set:
            train_features.append(feature)
            train_labels.append(int(label))
        else:
            val_features.append(feature)
            val_labels.append(int(label))

    train_ds = VoxCelebDataset(train_features, train_labels, augment=True)
    val_ds = VoxCelebDataset(val_features, val_labels, augment=False)
    print(
        f" Feature extraction complete: {len(train_ds)} train samples (augmented), "
        f"{len(val_ds)} validation samples."
    )
    return train_ds, val_ds, num_classes, sorted(files_by_speaker.keys())


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train VoiceEmbeddingCNN on VoxCeleb-style wav files.")
    parser.add_argument("--dataset-path", default=DATASET_PATH, help="Root folder with one subfolder per speaker.")
    parser.add_argument("--max-speakers", type=int, default=max_speakers)
    parser.add_argument("--samples-per-speaker", type=int, default=samples_per_speaker)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=LR)
    parser.add_argument("--target-frames", type=int, default=TARGET_FRAMES)
    parser.add_argument("--val-fraction", type=float, default=VAL_FRACTION)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--output",
        default=os.path.join(os.path.dirname(__file__), "model_weights.pth"),
        help="Where to save the backbone state_dict.",
    )
    return parser.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)

    train_ds, val_ds, num_classes, speakers = prepare_dataset(
        args.dataset_path,
        args.max_speakers,
        args.samples_per_speaker,
        target_frames=args.target_frames,
        seed=args.seed,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )

    backbone = build_model()
    model = SpeakerClassifier(backbone, num_classes=num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)

    best_val_acc = -1.0
    best_epoch = 0
    output_path = os.path.abspath(args.output)
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    print("=" * 65)
    print(
        f" Starting CNN training | speakers={num_classes} | device={device} | "
        f"params={sum(p.numel() for p in model.parameters()):,}"
    )
    print("=" * 65)

    for epoch in range(1, args.epochs + 1):
        epoch_start = time.time()
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for x_batch, y_batch in train_loader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)

            optimizer.zero_grad()
            logits, _ = model(x_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * len(y_batch)
            correct += (torch.argmax(logits, dim=1) == y_batch).sum().item()
            total += len(y_batch)

        train_loss = running_loss / max(total, 1)
        train_acc = (correct / max(total, 1)) * 100.0

        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for x_batch, y_batch in val_loader:
                x_batch = x_batch.to(device)
                y_batch = y_batch.to(device)
                logits, _ = model(x_batch)
                val_loss += criterion(logits, y_batch).item() * len(y_batch)
                val_correct += (torch.argmax(logits, dim=1) == y_batch).sum().item()
                val_total += len(y_batch)

        val_loss /= max(val_total, 1)
        val_acc = (val_correct / max(val_total, 1)) * 100.0
        elapsed = time.time() - epoch_start
        print(
            f"Epoch [{epoch:2d}/{args.epochs}] "
            f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:5.2f}% | "
            f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:5.2f}% | "
            f"Time: {elapsed:.2f}s"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            torch.save(backbone.state_dict(), output_path)

    metadata = {
        "model": "VoiceEmbeddingCNN",
        "embedding_dim": CNN_EMBEDDING_DIM,
        "num_speakers": num_classes,
        "speakers": speakers,
        "best_epoch": best_epoch,
        "best_val_accuracy": round(best_val_acc, 4),
        "feature_config": {
            "n_mfcc": N_MFCC,
            "n_fft": N_FFT,
            "hop_length": HOP_LENGTH,
            "target_frames": args.target_frames,
            "sample_rate": SAMPLE_RATE,
        },
        "training": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "seed": args.seed,
            "val_fraction": args.val_fraction,
        },
    }
    metadata_path = output_path + ".meta.json"
    with open(metadata_path, "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)

    print("\n" + "=" * 65)
    print(f" Training complete | best validation accuracy: {best_val_acc:.2f}%")
    print(f" Saved backbone weights: {output_path}")
    print(f" Saved training metadata: {metadata_path}")
    print("=" * 65)


if __name__ == "__main__":
    main()

"""
Training script for Voice-Based Authentication System.
Trains the VoiceEmbeddingCNN backbone on speaker identification using VoxCeleb dataset.
"""

import argparse
from pathlib import Path
import sys

# Ensure immediate unbuffered output in terminal and logs
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

import time
import numpy as np
import soundfile as sf
import librosa
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from ml.model import VoiceEmbeddingCNN
from ml.dataset import VoxCelebDataset
from ml.speaker_splits import DATASET_PATH, recordings_for_split

# ----------------- Configuration -----------------
max_speakers = 35
samples_per_speaker = 80

EPOCHS = 30
LR = 0.0005
BATCH_SIZE = 16
SAMPLE_RATE = 16000
TARGET_FRAMES = 80
# -------------------------------------------------


def load_feature_from_wav(file_path: str, sr: int = 16000, target_frames: int = 80) -> np.ndarray:
    """
    Read audio and extract (3, 40, target_frames) MFCC + delta + delta2 tensor.
    Reads first 2.5 seconds (40,000 samples) for fast, standardized representation.
    """
    try:
        data, orig_sr = sf.read(file_path, stop=40000, dtype="float32")
    except Exception:
        data, orig_sr = librosa.load(file_path, sr=sr, duration=2.5, mono=True)

    if data.ndim > 1:
        data = np.mean(data, axis=1)

    if orig_sr != sr:
        data = librosa.resample(data, orig_sr=orig_sr, target_sr=sr)

    # Silence/short audio padding
    if len(data) < 1024:
        data = np.pad(data, (0, 1024 - len(data)), mode="constant")

    # Extract MFCCs
    mfcc = librosa.feature.mfcc(y=data, sr=sr, n_mfcc=40, n_fft=1024, hop_length=512)
    # CMVN (mean-variance normalization)
    mfcc = (mfcc - np.mean(mfcc, axis=1, keepdims=True)) / (np.std(mfcc, axis=1, keepdims=True) + 1e-8)
    d1 = librosa.feature.delta(mfcc, order=1)
    d2 = librosa.feature.delta(mfcc, order=2)

    feat = np.stack([mfcc, d1, d2], axis=0)  # Shape: (3, 40, T)

    # Pad or slice to target_frames
    cur_frames = feat.shape[2]
    if cur_frames < target_frames:
        feat = np.pad(feat, ((0, 0), (0, 0), (0, target_frames - cur_frames)), mode="constant")
    else:
        feat = feat[:, :, :target_frames]

    return feat.astype(np.float32)


class SpeakerClassifier(nn.Module):
    """Classification model wrapping VoiceEmbeddingCNN backbone with dropout regularization."""

    def __init__(self, backbone: VoiceEmbeddingCNN, num_classes: int):
        super(SpeakerClassifier, self).__init__()
        self.backbone = backbone
        self.drop = nn.Dropout(0.3)
        self.classifier = nn.Linear(128, num_classes)

    def forward(self, x):
        emb = self.backbone(x)
        logits = self.classifier(self.drop(emb))
        return logits, emb


def prepare_dataset(dataset_path: str, max_spk: int, max_samples: int):
    print("=" * 65)
    print(f" Scanning dataset from: {dataset_path}")
    print(f" Target configuration: max_speakers={max_spk}, samples_per_speaker={max_samples}")
    print("=" * 65)

    items, num_classes = recordings_for_split(dataset_path, "train", max_spk, max_samples)
    file_list, labels_list = zip(*items)
    print(f" Selected {num_classes} speakers from the training split.")

    total_samples = len(file_list)
    print(f" Total audio files to load: {total_samples}")
    print(" Pre-extracting MFCC acoustic features into memory...")

    t0 = time.time()
    feature_list = []
    for idx, fpath in enumerate(file_list):
        feat = load_feature_from_wav(fpath, sr=SAMPLE_RATE, target_frames=TARGET_FRAMES)
        feature_list.append(feat)
        if (idx + 1) % 500 == 0 or (idx + 1) == total_samples:
            print(f"  Processed {idx + 1}/{total_samples} audio samples ({round(time.time() - t0, 1)}s)")

    features_array = np.stack(feature_list, axis=0)  # Shape: (N, 3, 40, target_frames)
    labels_array = np.array(labels_list, dtype=np.int64)

    # Hold out recordings within each training class for checkpoint selection.
    rng = np.random.default_rng(42)
    train_idx, val_idx = [], []
    for label in range(num_classes):
        indices = rng.permutation(np.flatnonzero(labels_array == label))
        validation_count = max(1, round(0.15 * len(indices)))
        val_idx.extend(indices[:validation_count])
        train_idx.extend(indices[validation_count:])

    # Train dataset with noise data augmentation; Val dataset without augmentation
    train_ds = VoxCelebDataset(features_array[train_idx], labels_array[train_idx], augment=True)
    val_ds = VoxCelebDataset(features_array[val_idx], labels_array[val_idx], augment=False)

    print(f" Feature extraction complete: {len(train_ds)} train samples (augmented), {len(val_ds)} validation samples.\n")
    return train_ds, val_ds, num_classes


def main():
    parser = argparse.ArgumentParser(description="Train the VoxCeleb speaker identification CNN.")
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("model_weights.pth"),
                        help="File for the backbone with the best validation accuracy")
    args = parser.parse_args()
    np.random.seed(42)  # Seed the feature noise added by VoxCelebDataset.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_ds, val_ds, num_classes = prepare_dataset(DATASET_PATH, max_speakers, samples_per_speaker)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

    # Initialize backbone and classifier
    torch.manual_seed(42)
    backbone = VoiceEmbeddingCNN(in_channels=3, embedding_dim=128)
    model = SpeakerClassifier(backbone, num_classes=num_classes).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)

    best_val_acc = -1.0
    output_weights_path = args.output

    print("=" * 65)
    print(" Starting CNN Speaker Identification Training")
    print("=" * 65)

    for epoch in range(1, EPOCHS + 1):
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
            preds = torch.argmax(logits, dim=1)
            correct += (preds == y_batch).sum().item()
            total += len(y_batch)

        train_loss = running_loss / total
        train_acc = (correct / total) * 100.0

        # Validation
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for x_batch, y_batch in val_loader:
                x_batch = x_batch.to(device)
                y_batch = y_batch.to(device)

                logits, _ = model(x_batch)
                loss = criterion(logits, y_batch)

                val_loss += loss.item() * len(y_batch)
                preds = torch.argmax(logits, dim=1)
                val_correct += (preds == y_batch).sum().item()
                val_total += len(y_batch)

        val_loss = val_loss / val_total
        val_acc = (val_correct / val_total) * 100.0
        epoch_time = time.time() - epoch_start

        print(
            f"Epoch [{epoch:2d}/{EPOCHS}] "
            f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:5.2f}% | "
            f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:5.2f}% | "
            f"Time: {epoch_time:.2f}s"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            # Save only the backbone feature extractor weights
            torch.save(backbone.state_dict(), output_weights_path)

    print("\n" + "=" * 65)
    print(f" Training Complete! Best Validation Accuracy: {best_val_acc:.2f}%")
    print(f" Saved backbone weights to: {output_weights_path}")
    print("=" * 65)


if __name__ == "__main__":
    main()

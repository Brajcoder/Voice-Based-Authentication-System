"""
Training and evaluation script for HybridVoiceEmbeddingNet (CNN + BiGRU + Attentive Pooling)
trained on MFCC, pitch (F0), tone (spectral shape), and speech cadence/energy features.
"""

import argparse
import json
import sys
import time
from functools import partial
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

import librosa
import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, roc_curve
from torch.utils.data import DataLoader, Dataset

from ml.evaluate_login import make_trials, score_trials
from ml.features import extract_hybrid_features
from ml.hybrid_model import HybridVoiceEmbeddingNet, extract_embedding_hybrid
from ml.speaker_splits import DATASET_PATH, SPLIT_FILE, recordings_for_split


def _pad_or_crop(arr: np.ndarray, target_frames: int) -> np.ndarray:
    t = arr.shape[-1]
    if t < target_frames:
        pad_cfg = [(0, 0)] * (arr.ndim - 1) + [(0, target_frames - t)]
        return np.pad(arr, pad_cfg, mode="constant")
    if t > target_frames:
        return arr[..., :target_frames]
    return arr


def load_hybrid_sample(file_path: str, sr: int = 16000, target_frames: int = 80):
    try:
        data, orig_sr = sf.read(file_path, stop=40000, dtype="float32")
    except Exception:
        data, orig_sr = librosa.load(file_path, sr=sr, duration=2.5, mono=True)
    if data.ndim > 1:
        data = np.mean(data, axis=1)
    if orig_sr != sr:
        data = librosa.resample(data, orig_sr=orig_sr, target_sr=sr)
    mfcc, prosody = extract_hybrid_features(data, sr=sr)
    return _pad_or_crop(mfcc, target_frames), _pad_or_crop(prosody, target_frames)


class HybridVoxCelebDataset(Dataset):
    def __init__(self, mfccs, prosodies, labels, augment: bool = False):
        self.mfccs = np.asarray(mfccs, dtype=np.float32)
        self.prosodies = np.asarray(prosodies, dtype=np.float32)
        self.labels = torch.from_numpy(np.asarray(labels, dtype=np.int64)).long()
        self.augment = augment

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        m = self.mfccs[idx].copy()
        p = self.prosodies[idx].copy()
        if self.augment:
            m += np.random.randn(*m.shape).astype(np.float32) * 0.01
            p += np.random.randn(*p.shape).astype(np.float32) * 0.01
            if np.random.rand() < 0.5:
                t_len = m.shape[-1]
                w = np.random.randint(4, 12)
                t0 = np.random.randint(0, max(1, t_len - w))
                m[:, :, t0 : t0 + w] = 0.0
                p[:, t0 : t0 + w] = 0.0
        return torch.from_numpy(m), torch.from_numpy(p), self.labels[idx]


class CosFaceHead(nn.Module):
    """Additive margin cosine classifier to optimize embeddings for cosine similarity."""

    def __init__(self, embedding_dim: int, num_classes: int, scale: float = 30.0, margin: float = 0.20):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_classes, embedding_dim))
        nn.init.xavier_uniform_(self.weight)
        self.scale = scale
        self.margin = margin

    def forward(self, emb: torch.Tensor, labels: torch.Tensor | None = None) -> torch.Tensor:
        w_norm = F.normalize(self.weight, p=2, dim=1)
        cosine = F.linear(emb, w_norm).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
        if labels is None:
            return cosine * self.scale
        one_hot = F.one_hot(labels, num_classes=cosine.size(1)).float()
        return self.scale * (cosine - one_hot * self.margin)


def evaluate_on_development(model: HybridVoiceEmbeddingNet) -> dict:
    groups = json.loads(SPLIT_FILE.read_text(encoding="utf-8"))
    dev_speakers = groups["development"]
    enrollment, probes = make_trials(DATASET_PATH, dev_speakers, seed=42)
    extractor = partial(extract_embedding_hybrid, model=model.eval())
    labels, scores = score_trials(extractor, enrollment, probes)
    auc = float(roc_auc_score(labels, scores))
    fpr, tpr, thresholds = roc_curve(labels, scores)
    valid = np.flatnonzero(fpr <= 0.01)
    idx = int(valid[-1]) if len(valid) else 0
    return {
        "roc_auc": round(auc, 4),
        "threshold_at_1pct_far": round(float(thresholds[idx]), 4),
        "tpr_at_1pct_far": round(float(tpr[idx]), 4),
        "fpr": round(float(fpr[idx]), 4),
        "genuine_trials": int(sum(labels)),
        "impostor_trials": int(len(labels) - sum(labels)),
    }


def main():
    parser = argparse.ArgumentParser(description="Train HybridVoiceEmbeddingNet on MFCC + pitch/tone/speech features.")
    parser.add_argument("--max-speakers", type=int, default=35)
    parser.add_argument("--samples-per-speaker", type=int, default=80)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--target-frames", type=int, default=80)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("hybrid_model_weights.pth"))
    args = parser.parse_args()

    torch.manual_seed(42)
    np.random.seed(42)

    items, num_classes = recordings_for_split(
        DATASET_PATH, "train", args.max_speakers, args.samples_per_speaker
    )
    file_list, labels_list = zip(*items)
    print(f"Extracting hybrid MFCC + pitch/tone features for {len(file_list)} files ({num_classes} speakers)...")
    t0 = time.time()
    mfccs, prosodies = [], []
    for idx, fpath in enumerate(file_list):
        m, p = load_hybrid_sample(fpath, sr=16000, target_frames=args.target_frames)
        mfccs.append(m)
        prosodies.append(p)
        if (idx + 1) % 500 == 0 or (idx + 1) == len(file_list):
            print(f"  {idx + 1}/{len(file_list)} ({time.time() - t0:.1f}s)")

    mfccs_arr = np.stack(mfccs, axis=0)
    pros_arr = np.stack(prosodies, axis=0)
    labels_arr = np.array(labels_list, dtype=np.int64)

    rng = np.random.default_rng(42)
    train_idx, val_idx = [], []
    for lbl in range(num_classes):
        idx = rng.permutation(np.flatnonzero(labels_arr == lbl))
        split = max(1, int(len(idx) * 0.85))
        train_idx.extend(idx[:split].tolist())
        val_idx.extend(idx[split:].tolist())

    train_ds = HybridVoxCelebDataset(mfccs_arr[train_idx], pros_arr[train_idx], labels_arr[train_idx], augment=True)
    val_ds = HybridVoxCelebDataset(mfccs_arr[val_idx], pros_arr[val_idx], labels_arr[val_idx], augment=False)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backbone = HybridVoiceEmbeddingNet().to(device)
    head = CosFaceHead(128, num_classes).to(device)
    optimizer = torch.optim.AdamW(
        list(backbone.parameters()) + list(head.parameters()), lr=args.lr, weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = nn.CrossEntropyLoss()

    best_val_acc = 0.0
    print(f"Training HybridVoiceEmbeddingNet on {device} for {args.epochs} epochs...")
    for epoch in range(1, args.epochs + 1):
        backbone.train()
        head.train()
        total_loss, correct, total = 0.0, 0, 0
        for m_b, p_b, y_b in train_loader:
            m_b, p_b, y_b = m_b.to(device), p_b.to(device), y_b.to(device)
            optimizer.zero_grad()
            emb = backbone(m_b, p_b)
            logits = head(emb, y_b)
            loss = criterion(logits, y_b)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * y_b.size(0)
            with torch.no_grad():
                pred = head(emb).argmax(dim=1)
                correct += int((pred == y_b).sum().item())
                total += y_b.size(0)
        scheduler.step()

        backbone.eval()
        head.eval()
        val_correct, val_total = 0, 0
        with torch.no_grad():
            for m_b, p_b, y_b in val_loader:
                m_b, p_b, y_b = m_b.to(device), p_b.to(device), y_b.to(device)
                pred = head(backbone(m_b, p_b)).argmax(dim=1)
                val_correct += int((pred == y_b).sum().item())
                val_total += y_b.size(0)
        val_acc = val_correct / max(1, val_total)
        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            torch.save(backbone.state_dict(), args.output)
        if epoch % 5 == 0 or epoch == 1 or epoch == args.epochs:
            print(
                f"Epoch {epoch:02d}/{args.epochs} | loss={total_loss/total:.4f} | "
                f"train_acc={correct/total:.3f} | val_acc={val_acc:.3f} (best={best_val_acc:.3f})"
            )

    backbone.load_state_dict(torch.load(args.output, map_location="cpu", weights_only=True))
    backbone.to("cpu").eval()
    dev_metrics = evaluate_on_development(backbone)
    print(f"Saved weights to {args.output}")
    print("Development verification metrics:", json.dumps(dev_metrics, indent=2))


if __name__ == "__main__":
    main()

"""
Hybrid CNN + BiGRU + Attentive Statistics Pooling speaker embedding model.
Combines 2D CNN spectro-temporal extraction on MFCC+delta+delta2 with 1D prosodic/tonal
features (pitch F0, delta-F0, spectral centroid, bandwidth, rolloff, ZCR, RMS energy)
and a bidirectional GRU sequence encoder.
"""

import os
import numpy as np
import soundfile as sf
import librosa
import torch
import torch.nn as nn
import torch.nn.functional as F

from ml.features import extract_hybrid_features


class AttentiveStatsPooling(nn.Module):
    """Weighted mean and standard deviation pooling over sequence frames."""

    def __init__(self, in_dim: int, bottleneck_dim: int = 128):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(in_dim, bottleneck_dim),
            nn.Tanh(),
            nn.Linear(bottleneck_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, time, dim)
        weights = F.softmax(self.attn(x), dim=1)  # (batch, time, 1)
        mean = torch.sum(weights * x, dim=1)
        var = torch.sum(weights * (x - mean.unsqueeze(1)) ** 2, dim=1)
        std = torch.sqrt(var.clamp(min=1e-6))
        return torch.cat([mean, std], dim=1)


class HybridVoiceEmbeddingNet(nn.Module):
    """
    Hybrid CNN + BiGRU speaker embedding network over MFCCs and pitch/tone/speech features.
    Produces an L2-normalized 128-dimensional speaker embedding.
    """

    def __init__(self, in_channels: int = 3, prosody_dim: int = 7, embedding_dim: int = 128):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=(3, 3), padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=(3, 3), padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.conv3 = nn.Conv2d(64, 64, kernel_size=(3, 3), padding=1)
        self.bn3 = nn.BatchNorm2d(64)

        self.prosody_proj = nn.Sequential(
            nn.Conv1d(prosody_dim, 32, kernel_size=3, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(),
        )

        # 64 channels * 5 freq bins + 32 prosody channels = 352
        self.gru = nn.GRU(
            input_size=64 * 5 + 32,
            hidden_size=128,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.2,
        )
        self.pool = AttentiveStatsPooling(in_dim=256, bottleneck_dim=128)
        self.fc1 = nn.Linear(512, 256)
        self.bn_fc = nn.BatchNorm1d(256)
        self.drop = nn.Dropout(0.2)
        self.fc2 = nn.Linear(256, embedding_dim)

    def forward(self, mfcc: torch.Tensor, prosody: torch.Tensor) -> torch.Tensor:
        # mfcc: (B, 3, 40, T), prosody: (B, 7, T)
        x = F.relu(self.bn1(self.conv1(mfcc)))
        x = F.max_pool2d(x, kernel_size=(2, 1))  # (B, 32, 20, T)
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.max_pool2d(x, kernel_size=(2, 1))  # (B, 64, 10, T)
        x = F.relu(self.bn3(self.conv3(x)))
        x = F.max_pool2d(x, kernel_size=(2, 1))  # (B, 64, 5, T)

        b, c, f, t = x.shape
        cnn_seq = x.reshape(b, c * f, t)  # (B, 320, T)
        pro_seq = self.prosody_proj(prosody)  # (B, 32, T)

        seq = torch.cat([cnn_seq, pro_seq], dim=1).transpose(1, 2)  # (B, T, 352)
        rnn_out, _ = self.gru(seq)  # (B, T, 256)
        pooled = self.pool(rnn_out)  # (B, 512)

        h = F.relu(self.bn_fc(self.fc1(pooled)))
        emb = self.fc2(self.drop(h))
        return F.normalize(emb, p=2, dim=1)


_HYBRID_MODEL_INSTANCE: HybridVoiceEmbeddingNet | None = None


def get_hybrid_model(weights_path: str | None = None) -> HybridVoiceEmbeddingNet:
    """Return or initialize the singleton HybridVoiceEmbeddingNet model."""
    global _HYBRID_MODEL_INSTANCE
    if _HYBRID_MODEL_INSTANCE is None or weights_path is not None:
        model = HybridVoiceEmbeddingNet()
        path = weights_path or os.path.join(os.path.dirname(__file__), "hybrid_model_weights.pth")
        if os.path.exists(path):
            state_dict = torch.load(path, map_location="cpu", weights_only=True)
            model.load_state_dict(state_dict)
        model.eval()
        if weights_path is None:
            _HYBRID_MODEL_INSTANCE = model
        return model
    return _HYBRID_MODEL_INSTANCE


def extract_embedding_hybrid(
    audio_input, sr: int = 16000, *, model: HybridVoiceEmbeddingNet | None = None
) -> np.ndarray:
    """Extract a normalized 128-D speaker embedding using HybridVoiceEmbeddingNet."""
    if isinstance(audio_input, str):
        data, orig_sr = sf.read(audio_input, stop=40000, dtype="float32")
        if data.ndim > 1:
            data = np.mean(data, axis=1)
        if orig_sr != sr:
            data = librosa.resample(data, orig_sr=orig_sr, target_sr=sr)
        signal = data
    else:
        signal = np.asarray(audio_input, dtype=np.float32)

    mfcc, prosody = extract_hybrid_features(signal, sr=sr)
    x_mfcc = torch.from_numpy(mfcc).unsqueeze(0).float()
    x_pro = torch.from_numpy(prosody).unsqueeze(0).float()

    if model is None:
        model = get_hybrid_model()
    with torch.no_grad():
        emb = model(x_mfcc, x_pro)

    vec = emb.squeeze(0).cpu().numpy().astype(np.float32)
    norm = np.linalg.norm(vec)
    return (vec / norm) if norm > 1e-6 else vec

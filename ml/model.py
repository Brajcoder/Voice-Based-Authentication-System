"""
Speaker embedding models and verification utilities.

Deliverables covered here:
- 10: ``VoiceEmbeddingCNN`` — 3-channel MFCC/delta/delta2 input, temporal
      statistical pooling, normalized 128-d output.
- 12: ``extract_embedding_cnn`` / ``extract_embedding`` — embedding generation,
      plus cosine similarity and SQLite serialization helpers.

Resemblyzer is imported lazily so the CNN path works in deployments where it
is not installed. The production endpoint still defaults to the 256-d
Resemblyzer d-vector; select ``model="cnn"`` for the 128-d CNN embedding.
"""

from __future__ import annotations

import io
import os
import pickle
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ml.audio_utils import ensure_1d, pad_or_truncate_frames
from ml.features import extract_acoustic_stats, extract_mfcc

CNN_EMBEDDING_DIM = 128
CNN_INPUT_FREQS = 40
CNN_TARGET_FRAMES = 80
DEFAULT_WEIGHTS_PATH = os.path.join(os.path.dirname(__file__), "model_weights.pth")


class VoiceEmbeddingCNN(nn.Module):
    """
    CNN speaker embedding extractor.

    Input:  ``(batch, 3, 40, time)`` where channels are MFCC, delta, delta2.
    Output: ``(batch, 128)`` L2-normalized speaker embeddings.

    Three 2-D convolution blocks halve the frequency axis (40 -> 20 -> 10 -> 5)
    without shrinking time. Mean + standard deviation over time give a fixed
    representation for variable-length utterances.
    """

    def __init__(self, in_channels: int = 3, embedding_dim: int = 128, dropout: float = 0.3):
        super().__init__()
        self.in_channels = in_channels
        self.embedding_dim = embedding_dim

        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=(3, 3), padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=(3, 3), padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.conv3 = nn.Conv2d(64, 64, kernel_size=(3, 3), padding=1)
        self.bn3 = nn.BatchNorm2d(64)

        # Mean and std over time: 64 channels * 5 freq bins * 2 = 640.
        self.fc1 = nn.Linear(64 * 5 * 2, 256)
        self.bn_fc = nn.BatchNorm1d(256)
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(256, embedding_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 4:
            raise ValueError(f"Expected (batch, 3, 40, time) input, got shape {tuple(x.shape)}.")
        if x.shape[1] != self.in_channels or x.shape[2] != CNN_INPUT_FREQS:
            raise ValueError(
                f"Expected {self.in_channels} channels and {CNN_INPUT_FREQS} MFCC bins, "
                f"got shape {tuple(x.shape)}."
            )

        x = F.relu(self.bn1(self.conv1(x)))
        x = F.max_pool2d(x, kernel_size=(2, 1))  # 40 -> 20
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.max_pool2d(x, kernel_size=(2, 1))  # 20 -> 10
        x = F.relu(self.bn3(self.conv3(x)))
        x = F.max_pool2d(x, kernel_size=(2, 1))  # 10 -> 5

        mean = torch.mean(x, dim=3)
        std = torch.std(x, dim=3, unbiased=False) + 1e-6
        stats = torch.cat([mean, std], dim=1).flatten(1)

        h = F.relu(self.bn_fc(self.fc1(stats)))
        h = self.dropout(h)
        emb = self.fc2(h)
        return F.normalize(emb, p=2, dim=1)


def build_model(
    embedding_dim: int = CNN_EMBEDDING_DIM,
    dropout: float = 0.3,
) -> VoiceEmbeddingCNN:
    """Factory used by both training and inference."""
    return VoiceEmbeddingCNN(in_channels=3, embedding_dim=embedding_dim, dropout=dropout)


def count_parameters(model: nn.Module) -> int:
    """Number of trainable parameters (useful in training logs)."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# CNN singleton / weight loading
# ---------------------------------------------------------------------------

_MODEL_INSTANCE: VoiceEmbeddingCNN | None = None


def _load_weights(model: VoiceEmbeddingCNN, weights_path: str) -> bool:
    """Load a raw state_dict or a ``{"state_dict": ...}`` checkpoint."""
    if not os.path.exists(weights_path):
        return False

    try:
        try:
            checkpoint = torch.load(weights_path, map_location="cpu", weights_only=True)
        except TypeError:  # torch < 2.0 does not accept weights_only
            checkpoint = torch.load(weights_path, map_location="cpu")

        state_dict = checkpoint.get("state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
        model.load_state_dict(state_dict, strict=True)
        return True
    except Exception as exc:
        print(f"[ML] Could not load weights from {weights_path}: {exc}")
        return False


def get_model(
    weights_path: str | None = None,
    force_reload: bool = False,
    require_weights: bool = False,
) -> VoiceEmbeddingCNN:
    """Return the shared CNN model, loading trained weights when present."""
    global _MODEL_INSTANCE

    if _MODEL_INSTANCE is not None and not force_reload:
        return _MODEL_INSTANCE

    torch.manual_seed(42)  # deterministic initialization
    model = build_model()
    path = weights_path or DEFAULT_WEIGHTS_PATH
    loaded = _load_weights(model, path)

    if require_weights and not loaded:
        raise RuntimeError(
            f"Trained CNN weights are required but were not loaded from {path}. "
            "Run `python -m ml.train` first."
        )
    if not loaded:
        print(f"[ML] No trained CNN weights found at {path}; using deterministic initialization.")

    model.eval()
    _MODEL_INSTANCE = model
    return model


# ---------------------------------------------------------------------------
# Resemblyzer singleton (lazy import)
# ---------------------------------------------------------------------------

_VOICE_ENCODER_INSTANCE: Any | None = None


def get_voice_encoder():
    """Return the shared Resemblyzer VoiceEncoder (imported on demand)."""
    global _VOICE_ENCODER_INSTANCE
    if _VOICE_ENCODER_INSTANCE is None:
        try:
            from resemblyzer import VoiceEncoder  # type: ignore
        except Exception as exc:
            raise RuntimeError(
                "Resemblyzer is required for the 256-d embedding path. "
                "Install it with `pip install -r requirements.txt`."
            ) from exc
        _VOICE_ENCODER_INSTANCE = VoiceEncoder()
    return _VOICE_ENCODER_INSTANCE


# ---------------------------------------------------------------------------
# Embedding generation (deliverable 12)
# ---------------------------------------------------------------------------

def _as_signal(audio_input, sr: int) -> np.ndarray:
    """Normalize file path / file-like / ndarray input to a mono float32 array."""
    if isinstance(audio_input, str):
        try:
            import soundfile as sf

            data, orig_sr = sf.read(audio_input, dtype="float32")
        except Exception:
            try:
                import librosa

                data, orig_sr = librosa.load(audio_input, sr=sr, mono=True)
            except Exception as exc:
                raise RuntimeError(f"Could not read audio file {audio_input!r}: {exc}") from exc
    elif hasattr(audio_input, "read"):
        try:
            import soundfile as sf

            data, orig_sr = sf.read(audio_input, dtype="float32")
        except Exception as exc:
            raise RuntimeError(f"Could not read audio stream: {exc}") from exc
    else:
        data, orig_sr = audio_input, sr

    data = np.asarray(data)
    if data.ndim > 1:
        data = np.mean(data, axis=1)

    signal = ensure_1d(data, "audio input")
    if orig_sr != sr:
        try:
            import librosa

            signal = librosa.resample(signal, orig_sr=orig_sr, target_sr=sr)
        except Exception as exc:
            raise RuntimeError(f"Could not resample audio from {orig_sr} to {sr} Hz: {exc}") from exc
    return signal.astype(np.float32, copy=False)


def l2_normalize(vector: np.ndarray) -> np.ndarray:
    """Return an L2-normalized float32 vector (zeros stay zeros)."""
    arr = np.asarray(vector, dtype=np.float32).flatten()
    norm = float(np.linalg.norm(arr))
    if norm > 1e-6:
        arr = arr / norm
    return arr.astype(np.float32, copy=False)


def _mfcc_tensor(signal: np.ndarray, sr: int, target_frames: int) -> torch.Tensor:
    """MFCC + delta + delta2 -> ``(1, 3, 40, target_frames)`` float tensor."""
    if signal.size < 1024:
        signal = np.pad(signal, (0, 1024 - signal.size), mode="constant")

    feat = extract_mfcc(signal, sr=sr, n_mfcc=CNN_INPUT_FREQS, include_deltas=True)
    tensor = np.stack(
        [
            feat[0:CNN_INPUT_FREQS],
            feat[CNN_INPUT_FREQS : 2 * CNN_INPUT_FREQS],
            feat[2 * CNN_INPUT_FREQS : 3 * CNN_INPUT_FREQS],
        ],
        axis=0,
    )
    tensor = pad_or_truncate_frames(tensor, target_frames, axis=-1)
    return torch.from_numpy(tensor.astype(np.float32)).unsqueeze(0).float()


def extract_embedding_cnn(
    audio_input,
    sr: int = 16000,
    variant: str = "pure",
    target_frames: int = CNN_TARGET_FRAMES,
    require_weights: bool = False,
) -> np.ndarray:
    """
    Generate a CNN speaker embedding from an audio sample.

    Args:
        audio_input: path, file-like object, or 1-D float32 numpy array.
        sr: Sample rate for array inputs (default 16000).
        variant: ``"pure"`` returns the full normalized 128-d CNN vector.
            ``"stats"`` returns the legacy 120 CNN dims + 8 acoustic statistics
            used to produce the published EER benchmark; kept for evaluation.
        target_frames: Time frames after padding/truncation (training uses 80).
        require_weights: Raise instead of falling back to random weights.

    Returns:
        1-D float32 embedding of length 128.
    """
    if variant not in ("pure", "stats"):
        raise ValueError("variant must be 'pure' or 'stats'.")

    signal = _as_signal(audio_input, sr)
    x = _mfcc_tensor(signal, sr, target_frames)
    model = get_model(require_weights=require_weights)

    with torch.no_grad():
        cnn_emb = model(x).squeeze(0).cpu().numpy().astype(np.float32)

    if variant == "pure":
        return l2_normalize(cnn_emb)

    # Legacy benchmark variant: 120 CNN dimensions + 8 normalized acoustic stats.
    stats = extract_acoustic_stats(signal, sr=sr)
    stats_norm = (stats - np.mean(stats)) / (np.std(stats) + 1e-8)
    return l2_normalize(np.concatenate([cnn_emb[:120], stats_norm[:8]]))


def extract_embedding(audio_input, sr: int = 16000, model: str = "resemblyzer") -> np.ndarray:
    """
    Generate a normalized speaker embedding (deliverable 12).

    ``model='resemblyzer'`` (default, 256-d) keeps production behavior;
    ``model='cnn'`` returns the 128-d CNN embedding from ``extract_embedding_cnn``.
    Do not mix models within one stored voice profile — re-enroll when switching.
    """
    if model == "cnn":
        return extract_embedding_cnn(audio_input, sr=sr, variant="pure")
    if model != "resemblyzer":
        raise ValueError("model must be 'resemblyzer' or 'cnn'.")

    encoder = get_voice_encoder()
    try:
        if isinstance(audio_input, str):
            from resemblyzer import preprocess_wav  # type: ignore

            wav = preprocess_wav(audio_input)
        else:
            from resemblyzer import preprocess_wav  # type: ignore

            wav = preprocess_wav(ensure_1d(audio_input, "audio input"), source_sr=sr)
    except ImportError as exc:
        raise RuntimeError("resemblyzer.preprocess_wav is unavailable.") from exc
    except Exception:
        wav = _as_signal(audio_input, sr)

    if np.asarray(wav).size == 0:
        wav = _as_signal(audio_input, sr)

    embedding = np.asarray(encoder.embed_utterance(wav), dtype=np.float32)
    return l2_normalize(embedding)


# ---------------------------------------------------------------------------
# Similarity and persistence helpers
# ---------------------------------------------------------------------------

def _single_cosine_similarity(e1: np.ndarray, e2: np.ndarray) -> float:
    """Cosine similarity between two 1-D embeddings."""
    v1 = np.asarray(e1, dtype=np.float32).flatten()
    v2 = np.asarray(e2, dtype=np.float32).flatten()

    if v1.size != v2.size:
        raise ValueError(
            f"Embedding dimension mismatch: {v1.size} vs {v2.size}. "
            "Enrolled templates and verification audio must use the same model."
        )

    norm1 = float(np.linalg.norm(v1))
    norm2 = float(np.linalg.norm(v2))
    if norm1 < 1e-6 or norm2 < 1e-6:
        return 0.0

    score = float(np.dot(v1, v2) / (norm1 * norm2))
    return max(-1.0, min(1.0, score))


def compute_similarity(embedding1, embedding2) -> float:
    """
    Cosine similarity in ``[-1, 1]``.

    When either argument is a collection of embeddings, the maximum score
    across all pairs is returned (multi-sample enrollment / verification).
    """
    is_list1 = isinstance(embedding1, (list, tuple)) or (
        isinstance(embedding1, np.ndarray) and embedding1.ndim == 2
    )
    is_list2 = isinstance(embedding2, (list, tuple)) or (
        isinstance(embedding2, np.ndarray) and embedding2.ndim == 2
    )

    if is_list1 and not is_list2:
        if len(embedding1) == 0:
            return 0.0
        return max(_single_cosine_similarity(emb, embedding2) for emb in embedding1)

    if is_list2 and not is_list1:
        if len(embedding2) == 0:
            return 0.0
        return max(_single_cosine_similarity(embedding1, emb) for emb in embedding2)

    if is_list1 and is_list2:
        if len(embedding1) == 0 or len(embedding2) == 0:
            return 0.0
        return max(
            _single_cosine_similarity(e1, e2)
            for e1 in embedding1
            for e2 in embedding2
        )

    return _single_cosine_similarity(embedding1, embedding2)


def embedding_to_bytes(embedding: np.ndarray) -> bytes:
    """Serialize a 1-D embedding to bytes for SQLite BLOB storage."""
    arr = np.asarray(embedding, dtype=np.float32)
    if arr.ndim != 1:
        raise ValueError(f"Expected a 1-D embedding, got shape {arr.shape}.")
    bio = io.BytesIO()
    np.save(bio, arr, allow_pickle=False)
    return bio.getvalue()


def bytes_to_embedding(data: bytes) -> np.ndarray:
    """Deserialize a single embedding from SQLite BLOB bytes."""
    bio = io.BytesIO(data)
    arr = np.load(bio, allow_pickle=False)
    return ensure_1d(arr, "stored embedding")


def embeddings_list_to_bytes(embeddings: list) -> bytes:
    """Serialize a list of embeddings for the multi-sample BLOB column.

    Note: pickle is kept for compatibility with existing databases. Only load
    database files from trusted sources.
    """
    clean_list = [np.asarray(e, dtype=np.float32) for e in embeddings]
    return pickle.dumps(clean_list)


def bytes_to_embeddings_list(data: bytes | None) -> list:
    """Deserialize a list of embeddings (pickle or ``np.load`` fallback)."""
    if not data:
        return []

    try:
        obj = pickle.loads(data)
        if isinstance(obj, list):
            return [ensure_1d(x, "stored embedding") for x in obj]
        if isinstance(obj, np.ndarray):
            if obj.ndim == 2:
                return [ensure_1d(row, "stored embedding") for row in obj]
            if obj.ndim == 1:
                return [ensure_1d(obj, "stored embedding")]
    except Exception:
        pass

    try:
        arr = np.load(io.BytesIO(data), allow_pickle=True)
        if isinstance(arr, np.ndarray):
            if arr.ndim == 2:
                return [ensure_1d(row, "stored embedding") for row in arr]
            if arr.ndim == 1:
                return [ensure_1d(arr, "stored embedding")]
            if arr.dtype == object:
                return [ensure_1d(x, "stored embedding") for x in arr.tolist()]
    except Exception:
        pass

    return []

"""
CNN-based speaker embedding model and verification utilities.
Provides:
- PyTorch VoiceEmbeddingCNN architecture
- High-level extract_embedding() function
- Cosine similarity computation
- Embedding serialization for SQLite storage
"""

import os
import io
import pickle
import soundfile as sf
import librosa
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ml.features import extract_mfcc, extract_acoustic_stats


class VoiceEmbeddingCNN(nn.Module):
    """
    Convolutional Neural Network for Speaker Voice Embedding extraction.
    Takes multi-channel audio features (MFCC, delta, delta2) and produces
    a normalized, compact 128-dimensional speaker embedding vector.
    Preserves frequency characteristics and uses temporal statistical pooling
    (mean and standard deviation) for duration-invariance.
    """

    def __init__(self, in_channels: int = 3, embedding_dim: int = 128):
        super(VoiceEmbeddingCNN, self).__init__()

        # Conv Block 1: frequency 40 -> 20
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=(3, 3), padding=1)
        self.bn1 = nn.BatchNorm2d(32)

        # Conv Block 2: frequency 20 -> 10
        self.conv2 = nn.Conv2d(32, 64, kernel_size=(3, 3), padding=1)
        self.bn2 = nn.BatchNorm2d(64)

        # Conv Block 3: frequency 10 -> 5
        self.conv3 = nn.Conv2d(64, 64, kernel_size=(3, 3), padding=1)
        self.bn3 = nn.BatchNorm2d(64)

        # Temporal statistical pooling aggregates mean + std over time frames (dim=3),
        # leaving frequency (5 bins) and channels (64): 64 * 5 * 2 = 640
        self.fc1 = nn.Linear(64 * 5 * 2, 256)
        self.bn_fc = nn.BatchNorm1d(256)
        self.dropout = nn.Dropout(0.3)
        self.fc2 = nn.Linear(256, embedding_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x shape: (batch, 3, n_mfcc=40, time_frames=T)
        """
        # Block 1
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.max_pool2d(x, kernel_size=(2, 1))  # freq 40 -> 20

        # Block 2
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.max_pool2d(x, kernel_size=(2, 1))  # freq 20 -> 10

        # Block 3
        x = F.relu(self.bn3(self.conv3(x)))
        x = F.max_pool2d(x, kernel_size=(2, 1))  # freq 10 -> 5

        # Temporal Statistical Pooling (mean and standard deviation along time dim=3)
        mean = torch.mean(x, dim=3)  # shape: (batch, 64, 5)
        std = torch.std(x, dim=3, unbiased=False) + 1e-6  # shape: (batch, 64, 5)

        # Concatenate along channel dim: shape (batch, 128, 5) -> flatten: (batch, 640)
        stats = torch.cat([mean, std], dim=1).flatten(1)

        # Projection to embedding space
        h = F.relu(self.bn_fc(self.fc1(stats)))
        h = self.dropout(h)
        emb = self.fc2(h)

        # L2 normalize the embedding
        emb = F.normalize(emb, p=2, dim=1)
        return emb


# Global singleton instance of the model
_MODEL_INSTANCE: VoiceEmbeddingCNN | None = None
_MODEL_LOAD_ERROR: str | None = None
_MODEL_WEIGHTS_LOADED: bool = False


def get_model() -> VoiceEmbeddingCNN:
    """Return or initialize the singleton VoiceEmbeddingCNN model."""
    global _MODEL_INSTANCE, _MODEL_LOAD_ERROR, _MODEL_WEIGHTS_LOADED
    if _MODEL_INSTANCE is None:
        torch.manual_seed(42)  # Deterministic initialization
        model = VoiceEmbeddingCNN(in_channels=3, embedding_dim=128)

        weights_path = os.path.join(os.path.dirname(__file__), "model_weights.pth")
        if os.path.exists(weights_path):
            try:
                state_dict = torch.load(weights_path, map_location="cpu")
                model.load_state_dict(state_dict)
                _MODEL_WEIGHTS_LOADED = True
                _MODEL_LOAD_ERROR = None
                print(f"[ML] Loaded trained weights from {weights_path}")
            except Exception as e:
                _MODEL_WEIGHTS_LOADED = False
                _MODEL_LOAD_ERROR = str(e)
                print(f"[ML] Could not load weights from {weights_path}: {e}")
        else:
            _MODEL_WEIGHTS_LOADED = False
            _MODEL_LOAD_ERROR = f"Weights file not found: {weights_path}"

        model.eval()
        _MODEL_INSTANCE = model
    return _MODEL_INSTANCE


from resemblyzer import VoiceEncoder, preprocess_wav

_VOICE_ENCODER_INSTANCE: VoiceEncoder | None = None
_ECAPA_MODEL_INSTANCE = None
_ECAPA_LOAD_ERROR: str | None = None
ECAPA_SAVEDIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "pretrained_models", "ecapa-tdnn")
)


def get_voice_encoder() -> VoiceEncoder:
    """Return or initialize the singleton Resemblyzer VoiceEncoder model."""
    global _VOICE_ENCODER_INSTANCE
    if _VOICE_ENCODER_INSTANCE is None:
        _VOICE_ENCODER_INSTANCE = VoiceEncoder()
    return _VOICE_ENCODER_INSTANCE


def get_ecapa_model():
    """
    Return or initialize the singleton SpeechBrain pretrained ECAPA-TDNN model.
    Caches weights under pretrained_models/ecapa-tdnn using LocalStrategy.COPY
    for Windows compatibility without requiring symlink privileges.
    """
    global _ECAPA_MODEL_INSTANCE, _ECAPA_LOAD_ERROR
    if _ECAPA_MODEL_INSTANCE is None:
        try:
            from speechbrain.inference.speaker import EncoderClassifier
            from speechbrain.utils.fetching import LocalStrategy

            os.makedirs(ECAPA_SAVEDIR, exist_ok=True)
            _ECAPA_MODEL_INSTANCE = EncoderClassifier.from_hparams(
                source="speechbrain/spkrec-ecapa-voxceleb",
                savedir=ECAPA_SAVEDIR,
                local_strategy=LocalStrategy.COPY,
                run_opts={"device": "cpu"},
            )
            _ECAPA_LOAD_ERROR = None
        except Exception as e:
            _ECAPA_LOAD_ERROR = str(e)
            raise RuntimeError(f"Failed to load SpeechBrain ECAPA-TDNN model: {e}") from e
    return _ECAPA_MODEL_INSTANCE


def get_models_status() -> dict:
    """Return live load/weight status for CNN, ECAPA-TDNN, and Resemblyzer models."""
    weights_path = os.path.join(os.path.dirname(__file__), "model_weights.pth")
    cnn_status = {
        "name": "VoiceEmbeddingCNN (Custom PyTorch)",
        "weights_path": weights_path,
        "weights_exists": os.path.exists(weights_path),
        "loaded": False,
        "trained": False,
        "embedding_dim": 128,
        "error": None,
    }
    try:
        get_model()
        cnn_status["loaded"] = True
        cnn_status["trained"] = bool(_MODEL_WEIGHTS_LOADED)
        cnn_status["error"] = _MODEL_LOAD_ERROR
    except Exception as e:
        cnn_status["error"] = str(e)

    ecapa_status = {
        "name": "ECAPA-TDNN (SpeechBrain VoxCeleb)",
        "savedir": ECAPA_SAVEDIR,
        "cached": os.path.isdir(ECAPA_SAVEDIR) and len(os.listdir(ECAPA_SAVEDIR)) > 0,
        "loaded": False,
        "pretrained": True,
        "embedding_dim": 192,
        "error": None,
    }
    try:
        get_ecapa_model()
        ecapa_status["loaded"] = True
        ecapa_status["cached"] = True
    except Exception as e:
        ecapa_status["error"] = str(e)

    resemblyzer_status = {
        "name": "Resemblyzer (Pretrained d-vector)",
        "loaded": False,
        "pretrained": True,
        "embedding_dim": 256,
        "error": None,
    }
    try:
        get_voice_encoder()
        resemblyzer_status["loaded"] = True
    except Exception as e:
        resemblyzer_status["error"] = str(e)

    return {
        "cnn": cnn_status,
        "ecapa_tdnn": ecapa_status,
        "resemblyzer": resemblyzer_status,
    }


def extract_embedding_cnn(audio_input, sr: int = 16000) -> np.ndarray:
    """
    Extract a normalized 128-dimensional speaker embedding using the trained VoiceEmbeddingCNN.
    Accepts file path (str), file-like object, or 1D float32 numpy array.
    """
    if isinstance(audio_input, str):
        data, orig_sr = sf.read(audio_input, stop=40000, dtype="float32")
        if data.ndim > 1:
            data = np.mean(data, axis=1)
        if orig_sr != sr:
            data = librosa.resample(data, orig_sr=orig_sr, target_sr=sr)
        signal = data
    else:
        signal = audio_input

    if len(signal) < 1024:
        signal = np.pad(signal, (0, 1024 - len(signal)), mode="constant")

    feat = extract_mfcc(signal, sr=sr, n_mfcc=40, include_deltas=True)
    mfcc = feat[0:40, :]
    delta = feat[40:80, :]
    delta2 = feat[80:120, :]
    tensor_input = np.stack([mfcc, delta, delta2], axis=0)  # (3, 40, T)
    x = torch.from_numpy(tensor_input).unsqueeze(0).float()

    model = get_model()
    with torch.no_grad():
        cnn_out = model(x)

    cnn_emb = cnn_out.squeeze(0).cpu().numpy().astype(np.float32)
    stats = extract_acoustic_stats(signal, sr=sr)
    stats_norm = (stats - np.mean(stats)) / (np.std(stats) + 1e-8)

    combined = np.concatenate([cnn_emb[:120], stats_norm[:8]], axis=0).astype(np.float32)
    norm = np.linalg.norm(combined)
    if norm > 1e-6:
        combined = combined / norm
    return combined


def extract_embedding(audio_input, sr: int = 16000) -> np.ndarray:
    """
    Extract a normalized 256-dimensional speaker embedding using Resemblyzer VoiceEncoder.
    Accepts file path (str), file-like object, or 1D float32 numpy array.
    """
    encoder = get_voice_encoder()
    try:
        if isinstance(audio_input, str):
            wav = preprocess_wav(audio_input)
        else:
            wav = preprocess_wav(audio_input, source_sr=sr)
    except Exception:
        wav = audio_input

    if len(wav) == 0:
        wav = audio_input

    embedding = encoder.embed_utterance(wav)
    embedding = np.asarray(embedding, dtype=np.float32)

    norm = np.linalg.norm(embedding)
    if norm > 1e-6:
        embedding = embedding / norm
    return embedding


def extract_embedding_ecapa(audio_input, sr: int = 16000) -> np.ndarray:
    """
    Extract an L2-normalized 192-dimensional speaker embedding using SpeechBrain's
    pretrained ECAPA-TDNN model (speechbrain/spkrec-ecapa-voxceleb).
    Accepts file path (str) or 1D float32 numpy array.
    """
    if isinstance(audio_input, str):
        try:
            data, orig_sr = sf.read(audio_input, dtype="float32")
            if data.ndim > 1:
                data = np.mean(data, axis=1)
            if orig_sr != 16000:
                data = librosa.resample(data, orig_sr=orig_sr, target_sr=16000)
        except Exception:
            data, _ = librosa.load(audio_input, sr=16000, mono=True)
        signal = np.asarray(data, dtype=np.float32)
    else:
        signal = np.asarray(audio_input, dtype=np.float32)
        if signal.ndim > 1:
            signal = np.mean(signal, axis=1)
        if sr != 16000:
            signal = librosa.resample(signal, orig_sr=sr, target_sr=16000)

    # Cap long evaluation files to 10s for consistent CPU inference, pad tiny clips
    max_samples = 16000 * 10
    if len(signal) > max_samples:
        signal = signal[:max_samples]
    if len(signal) < 1600:
        signal = np.pad(signal, (0, 1600 - len(signal)), mode="constant")

    classifier = get_ecapa_model()
    wav_tensor = torch.from_numpy(signal).unsqueeze(0).float()
    with torch.no_grad():
        emb_tensor = classifier.encode_batch(wav_tensor)

    embedding = emb_tensor.squeeze().cpu().numpy().astype(np.float32).flatten()
    norm = np.linalg.norm(embedding)
    if norm > 1e-6:
        embedding = embedding / norm
    return embedding


def _single_cosine_similarity(e1: np.ndarray, e2: np.ndarray) -> float:
    """Compute cosine similarity between two single 1D vectors."""
    v1 = np.asarray(e1, dtype=np.float32).flatten()
    v2 = np.asarray(e2, dtype=np.float32).flatten()

    norm1 = np.linalg.norm(v1)
    norm2 = np.linalg.norm(v2)

    if norm1 < 1e-6 or norm2 < 1e-6:
        return 0.0

    dot_product = float(np.dot(v1, v2) / (norm1 * norm2))
    return max(-1.0, min(1.0, dot_product))


def compute_similarity(embedding1, embedding2) -> float:
    """
    Compute cosine similarity between voice embeddings.
    If either embedding1 or embedding2 is a list/collection of stored embeddings,
    compares the test embedding against all stored embeddings and returns the
    maximum cosine similarity score as the final score.
    Returns float in range [-1.0, 1.0].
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
        scores = [_single_cosine_similarity(emb, embedding2) for emb in embedding1]
        return max(scores)

    if is_list2 and not is_list1:
        if len(embedding2) == 0:
            return 0.0
        scores = [_single_cosine_similarity(embedding1, emb) for emb in embedding2]
        return max(scores)

    if is_list1 and is_list2:
        if len(embedding1) == 0 or len(embedding2) == 0:
            return 0.0
        scores = [
            _single_cosine_similarity(e1, e2)
            for e1 in embedding1
            for e2 in embedding2
        ]
        return max(scores)

    return _single_cosine_similarity(embedding1, embedding2)


def embedding_to_bytes(embedding: np.ndarray) -> bytes:
    """Serialize numpy embedding array to binary bytes for SQLite BLOB storage."""
    arr = np.asarray(embedding, dtype=np.float32)
    bio = io.BytesIO()
    np.save(bio, arr, allow_pickle=False)
    return bio.getvalue()


def bytes_to_embedding(data: bytes) -> np.ndarray:
    """Deserialize binary bytes from SQLite BLOB to numpy embedding array."""
    bio = io.BytesIO(data)
    arr = np.load(bio, allow_pickle=False)
    return arr.astype(np.float32)


import pickle


def embeddings_list_to_bytes(embeddings: list) -> bytes:
    """Serialize a list of numpy arrays to binary bytes for SQLite BLOB storage."""
    clean_list = [np.asarray(e, dtype=np.float32) for e in embeddings]
    return pickle.dumps(clean_list)


def bytes_to_embeddings_list(data: bytes | None) -> list:
    """
    Deserialize binary bytes from SQLite BLOB to a list of numpy embedding arrays.
    Supports pickle and np.load (2D, 1D, or object array) for robust compatibility.
    """
    if not data:
        return []

    try:
        obj = pickle.loads(data)
        if isinstance(obj, list):
            return [np.asarray(x, dtype=np.float32) for x in obj]
        elif isinstance(obj, np.ndarray):
            if obj.ndim == 2:
                return [row.astype(np.float32) for row in obj]
            elif obj.ndim == 1:
                return [obj.astype(np.float32)]
    except Exception:
        pass

    try:
        bio = io.BytesIO(data)
        arr = np.load(bio, allow_pickle=True)
        if isinstance(arr, np.ndarray):
            if arr.ndim == 2:
                return [row.astype(np.float32) for row in arr]
            elif arr.ndim == 1:
                return [arr.astype(np.float32)]
            elif arr.dtype == object:
                return [np.asarray(x, dtype=np.float32) for x in arr.tolist()]
    except Exception:
        pass

    return []

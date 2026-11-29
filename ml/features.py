"""
Audio feature extraction module for Voice-Based Authentication.

Implements deliverable 9: 40 MFCC coefficients via ``librosa.feature.mfcc``,
with cepstral mean/variance normalization, delta and delta-delta coefficients,
plus fixed-size tensor assembly for the CNN (deliverable 10).
"""

import numpy as np
import librosa

from ml.audio_utils import ensure_1d, pad_or_truncate_frames


def extract_mfcc(
    signal: np.ndarray,
    sr: int = 16000,
    n_mfcc: int = 40,
    n_fft: int = 1024,
    hop_length: int = 512,
    include_deltas: bool = True,
    cmvn: bool = True,
) -> np.ndarray:
    """
    Extract MFCC features and optionally delta / delta-delta coefficients.

    Args:
        signal: 1D float32 audio signal.
        sr: Sample rate (default 16000).
        n_mfcc: Number of MFCC coefficients to compute (default 40).
        n_fft: FFT window size.
        hop_length: Number of audio samples between adjacent frames.
        include_deltas: If True, appends 1st and 2nd temporal derivatives.
        cmvn: Apply cepstral mean and variance normalization to the MFCCs.

    Returns:
        2D float32 numpy array of shape ``(feature_dim, time_frames)``.
        ``feature_dim`` is ``n_mfcc`` or ``n_mfcc * 3`` (e.g. 120) when deltas
        are included. Layout is ``[mfcc, delta, delta2]``.
    """
    if sr <= 0 or n_mfcc <= 0 or n_fft <= 0 or hop_length <= 0:
        raise ValueError("sr, n_mfcc, n_fft and hop_length must be positive.")

    samples = ensure_1d(signal, "audio signal")
    if samples.size < n_fft:
        samples = np.pad(samples, (0, n_fft - samples.size), mode="constant")

    mfccs = np.asarray(
        librosa.feature.mfcc(
            y=samples,
            sr=sr,
            n_mfcc=n_mfcc,
            n_fft=n_fft,
            hop_length=hop_length,
        ),
        dtype=np.float32,
    )
    mfccs = np.nan_to_num(mfccs, nan=0.0, posinf=0.0, neginf=0.0)

    if cmvn:
        mfccs = (mfccs - np.mean(mfccs, axis=1, keepdims=True)) / (
            np.std(mfccs, axis=1, keepdims=True) + 1e-8
        )

    if not include_deltas:
        return mfccs.astype(np.float32)

    delta = np.asarray(librosa.feature.delta(mfccs, order=1), dtype=np.float32)
    delta2 = np.asarray(librosa.feature.delta(mfccs, order=2), dtype=np.float32)
    combined = np.vstack([mfccs, delta, delta2])
    return np.nan_to_num(combined, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def extract_mel_spectrogram(
    signal: np.ndarray,
    sr: int = 16000,
    n_mels: int = 64,
    n_fft: int = 1024,
    hop_length: int = 512,
) -> np.ndarray:
    """
    Extract log Mel-spectrogram features.

    Returns:
        2D numpy array of shape (n_mels, time_frames).
    """
    signal = ensure_1d(signal, "audio signal")
    if signal.size < n_fft:
        signal = np.pad(signal, (0, n_fft - signal.size), mode="constant")

    melspec = librosa.feature.melspectrogram(
        y=signal,
        sr=sr,
        n_mels=n_mels,
        n_fft=n_fft,
        hop_length=hop_length,
    )
    # Convert power spectrogram to decibel units
    log_melspec = librosa.power_to_db(melspec, ref=np.max)
    return log_melspec.astype(np.float32)


def extract_acoustic_stats(signal: np.ndarray, sr: int = 16000) -> np.ndarray:
    """
    Extract high-level acoustic descriptors (spectral centroid, bandwidth,
    rolloff, and zero-crossing rate) that characterize individual speaker vocal tract.
    """
    signal = ensure_1d(signal, "audio signal")
    if signal.size < 1024:
        signal = np.pad(signal, (0, 1024 - signal.size), mode="constant")

    centroid = librosa.feature.spectral_centroid(y=signal, sr=sr)
    bandwidth = librosa.feature.spectral_bandwidth(y=signal, sr=sr)
    rolloff = librosa.feature.spectral_rolloff(y=signal, sr=sr)
    zcr = librosa.feature.zero_crossing_rate(y=signal)

    stats = np.array([
        np.mean(centroid),
        np.std(centroid),
        np.mean(bandwidth),
        np.std(bandwidth),
        np.mean(rolloff),
        np.std(rolloff),
        np.mean(zcr),
        np.std(zcr),
    ], dtype=np.float32)

    return stats


def extract_fixed_feature_tensor(
    signal: np.ndarray,
    sr: int = 16000,
    n_mfcc: int = 40,
    target_frames: int = 100,
    n_fft: int = 1024,
    hop_length: int = 512,
) -> np.ndarray:
    """
    Extract MFCC + delta + delta2 and normalize the time axis.

    Useful for fixed-size CNN batches; training uses ``target_frames=80``.

    Returns:
        3D float32 array of shape ``(3, n_mfcc, target_frames)`` with channels
        ordered as ``[mfcc, delta, delta2]``.
    """
    feat = extract_mfcc(
        signal,
        sr=sr,
        n_mfcc=n_mfcc,
        n_fft=n_fft,
        hop_length=hop_length,
        include_deltas=True,
    )
    tensor = np.stack(
        [feat[:n_mfcc], feat[n_mfcc : 2 * n_mfcc], feat[2 * n_mfcc : 3 * n_mfcc]],
        axis=0,
    )
    return pad_or_truncate_frames(tensor, target_frames, axis=-1).astype(np.float32)

"""
Audio preprocessing and cleaning module for Voice-Based Authentication.
Handles audio loading, mono conversion, resampling, silence removal,
amplitude normalization, and signal validation.
"""

import io
import os
import atexit
import tempfile
import threading
import numpy as np
import soundfile as sf
import librosa

# Track active temporary files for emergency cleanup on process exit
_ACTIVE_TEMP_FILES: set[str] = set()
_TEMP_FILES_LOCK = threading.Lock()


def _track_temp_file(path: str) -> None:
    """Register temporary file path for tracking."""
    with _TEMP_FILES_LOCK:
        _ACTIVE_TEMP_FILES.add(path)


def _cleanup_temp_file(path: str) -> None:
    """Remove a tracked temporary file and delete it from disk."""
    with _TEMP_FILES_LOCK:
        _ACTIVE_TEMP_FILES.discard(path)
    try:
        if os.path.exists(path):
            os.unlink(path)
    except OSError:
        pass


@atexit.register
def cleanup_temp_files() -> None:
    """
    Module-level atexit handler that cleans up any remaining temporary files
    if the Flask process exits unexpectedly.
    """
    with _TEMP_FILES_LOCK:
        remaining_files = list(_ACTIVE_TEMP_FILES)
        _ACTIVE_TEMP_FILES.clear()

    for path in remaining_files:
        try:
            if os.path.exists(path):
                os.unlink(path)
        except OSError:
            pass


def load_audio(audio_source, target_sr: int = 16000) -> tuple[np.ndarray, int]:
    """
    Load audio from various sources (bytes, file-like object, file path, or FileStorage).
    Converts to mono and resamples to target_sr.

    Args:
        audio_source: bytes, io.BytesIO, file path (str), or werkzeug FileStorage.
        target_sr: Target sample rate in Hz (default: 16000).

    Returns:
        tuple (signal, sr): 1D float32 numpy array and sample rate.
    """
    audio_bytes = None
    file_path = None

    if isinstance(audio_source, bytes):
        audio_bytes = audio_source
    elif hasattr(audio_source, "read"):
        # FileStorage or BytesIO
        audio_bytes = audio_source.read()
    elif isinstance(audio_source, str) and os.path.exists(audio_source):
        file_path = audio_source
    else:
        raise ValueError("Unsupported audio_source type or non-existent file path.")

    # Try loading from bytes directly with soundfile
    if audio_bytes is not None:
        try:
            bio = io.BytesIO(audio_bytes)
            data, sr = sf.read(bio, dtype="float32")
        except Exception:
            # Fallback: write to temp file and try librosa
            tmp_path = None
            try:
                with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
                    tmp_path = tmp.name
                    _track_temp_file(tmp_path)
                    tmp.write(audio_bytes)

                data, sr = librosa.load(tmp_path, sr=target_sr, mono=True)
                return data.astype(np.float32), target_sr
            finally:
                if tmp_path:
                    _cleanup_temp_file(tmp_path)
    else:
        # Load directly from file path
        try:
            data, sr = sf.read(file_path, dtype="float32")
        except Exception:
            data, sr = librosa.load(file_path, sr=target_sr, mono=True)
            return data.astype(np.float32), target_sr

    # Ensure 1D mono
    if data.ndim > 1:
        data = np.mean(data, axis=1)

    # Resample if needed
    if sr != target_sr:
        data = librosa.resample(data, orig_sr=sr, target_sr=target_sr)
        sr = target_sr

    return data.astype(np.float32), sr


def remove_silence(signal: np.ndarray, top_db: float = 25.0) -> np.ndarray:
    """
    Trim leading and trailing silence from the audio signal using energy threshold.
    """
    if len(signal) == 0:
        return signal

    # librosa.effects.trim splits and trims silence below top_db
    try:
        trimmed, _ = librosa.effects.trim(signal, top_db=top_db)
        if len(trimmed) > 0:
            return trimmed
    except Exception:
        pass
    return signal


def normalize_amplitude(signal: np.ndarray, target_peak: float = 0.95) -> np.ndarray:
    """
    Normalize signal amplitude to prevent clipping and balance volume variations.
    """
    if len(signal) == 0:
        return signal

    max_val = np.max(np.abs(signal))
    if max_val > 1e-6:
        signal = signal * (target_peak / max_val)
    return signal


def clean_audio(
    signal: np.ndarray,
    sr: int = 16000,
    top_db: float = 25.0,
    min_duration: float = 0.5,
) -> np.ndarray:
    """
    Apply silence trimming, normalization, and quality validation.

    Args:
        signal: 1D numpy array of audio samples.
        sr: Sample rate (default: 16000).
        top_db: Decibels below peak to consider silence.
        min_duration: Minimum duration in seconds of clean audio required.

    Returns:
        Cleaned 1D numpy array.
    """
    # Remove silence
    trimmed = remove_silence(signal, top_db=top_db)

    # Check minimum duration
    duration = len(trimmed) / sr
    if duration < min_duration:
        raise ValueError(
            f"Voice recording too short ({duration:.2f}s). Please speak clearly for at least {min_duration} seconds."
        )

    # Normalize amplitude
    normalized = normalize_amplitude(trimmed)
    return normalized.astype(np.float32)


def preprocess_audio(audio_source, target_sr: int = 16000) -> tuple[np.ndarray, int]:
    """
    High-level entry point to load and clean an audio sample.
    """
    raw_signal, sr = load_audio(audio_source, target_sr=target_sr)
    cleaned_signal = clean_audio(raw_signal, sr=sr)
    return cleaned_signal, sr


def reduce_noise(signal: np.ndarray, sr: int = 16000, prop_decrease: float = 0.70) -> np.ndarray:
    """
    Fast vectorized spectral gating using scipy.signal STFT/ISTFT to attenuate
    stationary background noise without librosa/numba warmup overhead.
    """
    from scipy.signal import istft, stft

    signal = np.asarray(signal, dtype=np.float32)
    if len(signal) < 1024:
        return signal
    _, _, zxx = stft(signal, fs=sr, nperseg=1024, noverlap=768)
    mag = np.abs(zxx)
    phase = np.angle(zxx)
    frame_energy = np.mean(mag, axis=0)
    k = max(1, int(0.15 * len(frame_energy)))
    quiet_idx = np.argpartition(frame_energy, k - 1)[:k]
    noise_profile = np.mean(mag[:, quiet_idx], axis=1, keepdims=True)
    threshold = noise_profile * 1.5
    gain = np.where(mag >= threshold, 1.0, np.maximum(1.0 - prop_decrease, mag / (threshold + 1e-8)))
    _, cleaned = istft(mag * gain * np.exp(1j * phase), fs=sr, nperseg=1024, noverlap=768)
    if len(cleaned) < len(signal):
        cleaned = np.pad(cleaned, (0, len(signal) - len(cleaned)))
    return cleaned[: len(signal)].astype(np.float32)


def segment_speech(signal: np.ndarray, sr: int = 16000, top_db: float = 25.0) -> list[np.ndarray]:
    """Segment non-silent speech regions using energy thresholding."""
    signal = np.asarray(signal, dtype=np.float32)
    if len(signal) == 0:
        return []
    intervals = librosa.effects.split(signal, top_db=top_db)
    return [signal[start:end] for start, end in intervals if end > start]


def analyze_audio_quality(signal: np.ndarray, sr: int = 16000) -> dict:
    """
    Compute fast audio quality diagnostics: total duration, active speech duration,
    RMS level (dBFS), peak amplitude, clipping ratio, and estimated SNR (dB).
    """
    signal = np.asarray(signal, dtype=np.float32)
    duration = float(len(signal) / sr) if sr > 0 else 0.0
    if len(signal) == 0:
        return {
            "duration_sec": 0.0,
            "speech_duration_sec": 0.0,
            "rms_db": -120.0,
            "peak": 0.0,
            "clipping_ratio": 0.0,
            "estimated_snr_db": 0.0,
            "warnings": ["Empty audio signal."],
        }

    peak = float(np.max(np.abs(signal)))
    rms = float(np.sqrt(np.mean(signal ** 2)) + 1e-12)
    rms_db = float(20.0 * np.log10(rms))
    clipping_ratio = float(np.mean(np.abs(signal) >= 0.99))

    frame_len = min(512, len(signal))
    hop = max(1, frame_len // 2)
    n_frames = max(1, (len(signal) - frame_len) // hop + 1)
    if len(signal) >= frame_len:
        idx = np.arange(frame_len)[None, :] + (np.arange(n_frames) * hop)[:, None]
        frames = signal[idx]
        frame_rms = np.sqrt(np.mean(frames ** 2, axis=1))
    else:
        frame_rms = np.array([rms], dtype=np.float32)

    noise_floor = float(np.percentile(frame_rms, 15) + 1e-8)
    speech_level = float(np.percentile(frame_rms, 90) + 1e-8)
    snr_db = float(20.0 * np.log10(speech_level / noise_floor))

    # Active speech frames (within 25 dB of peak frame RMS)
    active_thresh = float(np.max(frame_rms)) * (10.0 ** (-25.0 / 20.0))
    speech_duration = float(np.sum(frame_rms >= active_thresh) * hop / sr) if sr > 0 else 0.0
    speech_duration = min(duration, speech_duration)

    warnings = []
    if speech_duration < 0.5:
        warnings.append("Very little active speech detected.")
    if peak < 0.02:
        warnings.append("Microphone input level is very quiet.")
    if clipping_ratio > 0.01:
        warnings.append("Audio clipping detected; move slightly farther from mic.")
    if snr_db < 8.0:
        warnings.append("High background noise detected.")

    return {
        "duration_sec": round(duration, 2),
        "speech_duration_sec": round(speech_duration, 2),
        "rms_db": round(rms_db, 1),
        "peak": round(peak, 4),
        "clipping_ratio": round(clipping_ratio, 4),
        "estimated_snr_db": round(snr_db, 1),
        "warnings": warnings,
    }


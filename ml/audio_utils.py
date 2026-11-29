"""
Dependency-light NumPy helpers shared by audio preprocessing and feature extraction.

Only NumPy is required here so these primitives can be unit-tested without
installing librosa / torch / webrtcvad. Higher-level modules (preprocess.py,
features.py) build on top of these helpers.
"""

from __future__ import annotations

import numpy as np


def ensure_1d(signal, name: str = "signal") -> np.ndarray:
    """Return a finite, one-dimensional float32 array for ``signal``."""
    arr = np.asarray(signal, dtype=np.float32)
    if arr.ndim == 2 and 1 in arr.shape:
        arr = arr.reshape(-1)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be a 1-D audio array, got shape {arr.shape}.")
    if arr.size == 0:
        raise ValueError(f"{name} is empty.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains NaN or infinite samples.")
    return arr.astype(np.float32, copy=False)


def frame_signal(
    signal: np.ndarray,
    frame_size: int,
    hop_size: int,
) -> np.ndarray:
    """Split a signal into overlapping frames, zero-padding the tail.

    Returns an array of shape ``(n_frames, frame_size)``.
    """
    if frame_size <= 0 or hop_size <= 0:
        raise ValueError("frame_size and hop_size must be positive.")

    samples = ensure_1d(signal)
    if samples.size < frame_size:
        samples = np.pad(samples, (0, frame_size - samples.size), mode="constant")

    # Pad so the final frame is complete.
    remainder = (samples.size - frame_size) % hop_size
    if remainder:
        samples = np.pad(samples, (0, hop_size - remainder), mode="constant")

    n_frames = 1 + (samples.size - frame_size) // hop_size
    starts = np.arange(n_frames, dtype=np.int64)[:, None] * hop_size
    offsets = np.arange(frame_size, dtype=np.int64)[None, :]
    return samples[starts + offsets]


def frame_rms(frames: np.ndarray) -> np.ndarray:
    """Root-mean-square energy for each row of a framed signal."""
    frames = np.asarray(frames, dtype=np.float32)
    if frames.ndim != 2:
        raise ValueError("frames must be a 2-D array.")
    return np.sqrt(np.mean(frames**2, axis=1) + 1e-12).astype(np.float32)


def _close_gaps(mask: np.ndarray, max_gap_frames: int) -> np.ndarray:
    """Fill short False runs that sit between two True runs."""
    if max_gap_frames <= 0 or mask.size == 0:
        return mask.copy()

    result = mask.copy()
    i = 0
    while i < result.size:
        if result[i]:
            i += 1
            continue
        j = i
        while j < result.size and not result[j]:
            j += 1
        if 0 < i and j < result.size and (j - i) <= max_gap_frames:
            result[i:j] = True
        i = j
    return result


def _drop_short_runs(mask: np.ndarray, min_run_frames: int) -> np.ndarray:
    """Remove short True runs (clicks / brief noise bursts)."""
    if min_run_frames <= 1 or mask.size == 0:
        return mask.copy()

    result = mask.copy()
    i = 0
    while i < result.size:
        if not result[i]:
            i += 1
            continue
        j = i
        while j < result.size and result[j]:
            j += 1
        if j - i < min_run_frames:
            result[i:j] = False
        i = j
    return result


def energy_vad_mask(
    signal: np.ndarray,
    sr: int = 16000,
    frame_ms: int = 20,
    hop_ms: int = 10,
    sensitivity: float = 0.25,
    max_gap_ms: int = 300,
    min_speech_ms: int = 100,
) -> np.ndarray:
    """Energy-based voice activity mask (one boolean per frame).

    The threshold sits between the estimated noise floor (20th percentile of
    frame RMS) and the speech peak (95th percentile), which adapts to both
    quiet recordings and recordings with a constant low-level noise floor.
    """
    samples = ensure_1d(signal)
    frame_size = max(1, int(sr * frame_ms / 1000))
    hop_size = max(1, int(sr * hop_ms / 1000))
    frames = frame_signal(samples, frame_size, hop_size)
    rms = frame_rms(frames)

    noise_floor = float(np.percentile(rms, 20))
    peak = float(np.percentile(rms, 95))
    threshold = noise_floor + max(0.0, min(1.0, sensitivity)) * max(
        peak - noise_floor, 1e-6
    )
    threshold = max(threshold, 1e-5)

    mask = rms > threshold
    mask = _close_gaps(mask, max(1, int(max_gap_ms / max(hop_ms, 1))))
    mask = _drop_short_runs(mask, max(1, int(min_speech_ms / max(hop_ms, 1))))
    return mask


def webrtc_vad_mask(
    signal: np.ndarray,
    sr: int = 16000,
    frame_ms: int = 20,
    hop_ms: int = 10,
    mode: int = 2,
    max_gap_ms: int = 300,
    min_speech_ms: int = 100,
) -> np.ndarray:
    """Voice activity mask from the optional ``webrtcvad`` package.

    Raises ``RuntimeError`` when the package is unavailable or the sample
    rate / frame duration is unsupported by WebRTC VAD.
    """
    if sr not in (8000, 16000, 32000, 48000):
        raise RuntimeError(f"WebRTC VAD does not support sample rate {sr} Hz.")
    if frame_ms not in (10, 20, 30):
        raise RuntimeError("WebRTC VAD frame duration must be 10, 20 or 30 ms.")

    try:
        import webrtcvad  # type: ignore
    except Exception as exc:  # pragma: no cover - depends on optional package
        raise RuntimeError("webrtcvad is not installed.") from exc

    samples = ensure_1d(signal)
    frame_size = int(sr * frame_ms / 1000)
    hop_size = max(1, int(sr * hop_ms / 1000))
    frames = frame_signal(samples, frame_size, hop_size)

    pcm = (np.clip(frames, -1.0, 1.0) * 32767.0).astype("<i2")
    vad = webrtcvad.Vad(max(0, min(3, int(mode))))
    frame_bytes = pcm.dtype.itemsize * frame_size
    mask = np.array(
        [
            bool(vad.is_speech(row.tobytes()[:frame_bytes], sr))
            for row in pcm
        ],
        dtype=bool,
    )

    mask = _close_gaps(mask, max(1, int(max_gap_ms / max(hop_ms, 1))))
    mask = _drop_short_runs(mask, max(1, int(min_speech_ms / max(hop_ms, 1))))
    return mask


def build_speech_mask(
    signal: np.ndarray,
    sr: int = 16000,
    method: str = "auto",
    frame_ms: int = 20,
    hop_ms: int = 10,
    vad_mode: int = 2,
    **kwargs,
) -> np.ndarray:
    """Build a voice activity mask.

    ``method='auto'`` tries WebRTC VAD first and transparently falls back to
    the energy detector; ``'webrtc'`` and ``'energy'`` force one approach.
    """
    method = method.lower()
    if method in ("auto", "webrtc"):
        try:
            return webrtc_vad_mask(
                signal,
                sr=sr,
                frame_ms=frame_ms,
                hop_ms=hop_ms,
                mode=vad_mode,
                **kwargs,
            )
        except Exception:
            if method == "webrtc":
                raise
    elif method != "energy":
        raise ValueError(f"Unknown VAD method: {method!r}.")

    return energy_vad_mask(
        signal,
        sr=sr,
        frame_ms=frame_ms,
        hop_ms=hop_ms,
        **kwargs,
    )


def mask_to_segments(
    mask: np.ndarray,
    n_samples: int,
    sr: int = 16000,
    frame_ms: int = 20,
    hop_ms: int = 10,
    pad_ms: int = 50,
    min_segment_ms: int = 200,
) -> list[tuple[int, int]]:
    """Convert a frame-level mask to ``(start, end)`` sample ranges."""
    mask = np.asarray(mask, dtype=bool).ravel()
    if mask.size == 0 or n_samples <= 0:
        return []

    frame_samples = int(sr * frame_ms / 1000)
    hop_samples = max(1, int(sr * hop_ms / 1000))
    pad_samples = int(sr * pad_ms / 1000)
    min_segment_samples = int(sr * min_segment_ms / 1000)

    segments: list[tuple[int, int]] = []
    i = 0
    while i < mask.size:
        if not mask[i]:
            i += 1
            continue
        j = i
        while j < mask.size and mask[j]:
            j += 1

        start = max(0, i * hop_samples - pad_samples)
        end = min(n_samples, (j - 1) * hop_samples + frame_samples + pad_samples)
        if end > start and (end - start) >= min_segment_samples:
            if segments and start <= segments[-1][1]:
                segments[-1] = (segments[-1][0], max(segments[-1][1], end))
            else:
                segments.append((start, end))
        i = j

    return segments


def apply_segments(signal: np.ndarray, segments: list[tuple[int, int]]) -> np.ndarray:
    """Concatenate the requested sample ranges into a single signal."""
    samples = ensure_1d(signal)
    if not segments:
        return samples[:0].copy()
    chunks = [samples[max(0, start) : min(samples.size, end)] for start, end in segments]
    chunks = [chunk for chunk in chunks if chunk.size]
    if not chunks:
        return samples[:0].copy()
    return np.concatenate(chunks).astype(np.float32, copy=False)


def segment_speech(
    signal: np.ndarray,
    sr: int = 16000,
    method: str = "auto",
    frame_ms: int = 20,
    hop_ms: int = 10,
    vad_mode: int = 2,
    pad_ms: int = 50,
    min_segment_ms: int = 200,
    **kwargs,
) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Remove non-speech regions and return ``(clean_signal, segments)``."""
    samples = ensure_1d(signal)
    mask = build_speech_mask(
        samples,
        sr=sr,
        method=method,
        frame_ms=frame_ms,
        hop_ms=hop_ms,
        vad_mode=vad_mode,
        **kwargs,
    )
    segments = mask_to_segments(
        mask,
        samples.size,
        sr=sr,
        frame_ms=frame_ms,
        hop_ms=hop_ms,
        pad_ms=pad_ms,
        min_segment_ms=min_segment_ms,
    )
    return apply_segments(samples, segments), segments


def pad_or_truncate_frames(
    features: np.ndarray,
    target_frames: int,
    axis: int = -1,
) -> np.ndarray:
    """Pad with zeros or slice a feature array to ``target_frames`` on ``axis``."""
    if target_frames <= 0:
        raise ValueError("target_frames must be positive.")

    arr = np.asarray(features)
    axis %= arr.ndim
    current = arr.shape[axis]
    if current == target_frames:
        return arr

    if current < target_frames:
        pad_width = [(0, 0)] * arr.ndim
        pad_width[axis] = (0, target_frames - current)
        return np.pad(arr, pad_width, mode="constant")

    index = [slice(None)] * arr.ndim
    start = (current - target_frames) // 2
    index[axis] = slice(start, start + target_frames)
    return arr[tuple(index)]


def clipping_ratio(signal: np.ndarray, threshold: float = 0.99) -> float:
    """Fraction of samples at (or beyond) the given amplitude threshold."""
    samples = ensure_1d(signal)
    return float(np.mean(np.abs(samples) >= threshold))


def estimate_noise_floor(signal: np.ndarray, sr: int = 16000) -> float:
    """Estimate background noise level from the quietest 20% of frames."""
    samples = ensure_1d(signal)
    frames = frame_signal(samples, max(1, int(sr * 0.02)), max(1, int(sr * 0.01)))
    return float(np.percentile(frame_rms(frames), 20))

"""
Acoustic anti-spoofing / liveness heuristic check for Voice-Based Authentication.

Note on scope & limitations:
- This module performs signal-level acoustic checks (spectral flatness, high-frequency
  rolloff, and frame-to-frame spectral flux) as an independent check alongside the
  random spoken-digit replay defense.
- It is NOT an ASVspoof-trained neural countermeasure (ASVspoof datasets are not
  included in this local repository).
"""

import numpy as np
import librosa


def check_liveness_and_spoof(signal: np.ndarray, sr: int = 16000) -> dict:
    """
    Evaluate acoustic indicators of synthetic speech or loudspeaker replay.

    Returns a dict with:
      - passed (bool): True if no strong spoof/replay anomaly is detected
      - spoof_score (float in [0, 1]): higher means more anomalous
      - risk_level ("low" | "medium" | "high")
      - signals (dict): measured acoustic features
    """
    signal = np.asarray(signal, dtype=np.float32)
    if len(signal) < 1024:
        return {
            "passed": False,
            "spoof_score": 1.0,
            "risk_level": "high",
            "signals": {"reason": "audio_too_short"},
            "note": "Audio too short for liveness analysis.",
        }

    stft_mag = np.abs(librosa.stft(signal, n_fft=1024, hop_length=256)) + 1e-8
    freqs = librosa.fft_frequencies(sr=sr, n_fft=1024)

    total_energy = float(np.sum(stft_mag ** 2)) + 1e-12
    hf_mask = freqs >= 6000.0
    hf_ratio = float(np.sum((stft_mag[hf_mask, :] ** 2)) / total_energy)

    flatness = float(np.mean(librosa.feature.spectral_flatness(S=stft_mag)))

    # Frame-to-frame normalized spectral flux: natural speech has dynamic transitions
    norm_mag = stft_mag / (np.sum(stft_mag, axis=0, keepdims=True) + 1e-8)
    flux = float(np.mean(np.sqrt(np.sum(np.diff(norm_mag, axis=1) ** 2, axis=0))))

    # Heuristic risk score in [0, 1]
    risk = 0.0
    if flux < 0.015:
        risk += 0.45  # Unnaturally static/looped spectrum
    if flatness > 0.45:
        risk += 0.65  # Non-harmonic broadband noise / heavy synthetic distortion
    elif flatness > 0.25:
        risk += 0.35
    if hf_ratio < 1e-4:
        risk += 0.15  # High-frequency cutoff (narrowband/telephony/playback)
    risk = min(1.0, round(risk, 4))

    if risk >= 0.65:
        risk_level = "high"
    elif risk >= 0.35:
        risk_level = "medium"
    else:
        risk_level = "low"

    return {
        "passed": bool(risk < 0.65),
        "spoof_score": risk,
        "risk_level": risk_level,
        "signals": {
            "high_freq_ratio": round(hf_ratio, 6),
            "spectral_flatness": round(flatness, 4),
            "spectral_flux": round(flux, 4),
        },
        "note": "Acoustic heuristic check (paired with 6-digit challenge for replay defense).",
    }

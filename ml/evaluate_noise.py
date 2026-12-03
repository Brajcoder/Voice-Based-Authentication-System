"""Evaluate original and noise-mixed login recordings at frozen development cutoffs."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfilt

from ml.evaluate_login import checked_embedding, embed, load_extractors, make_trials, metrics
from ml.model import compute_similarity
from ml.preprocess import clean_audio, load_audio
from ml.speaker_splits import DATASET_PATH, SPLIT_FILE


SNR_LEVELS = (20, 10, 0)
HERE = Path(__file__).resolve().parent


def rms(wave):
    return np.sqrt(np.mean(np.square(wave, dtype=np.float64)))


def mix_at_snr(wave, noise, snr_db):
    signal_rms, noise_rms = rms(wave), rms(noise)
    if min(signal_rms, noise_rms) <= 0:
        raise ValueError("Cannot set an SNR for silent speech or noise")
    mixed = wave + noise * (signal_rms / noise_rms * 10 ** (-snr_db / 20))
    # Apply the same gain to speech and noise to preserve the ratio and avoid clipping.
    return (mixed / max(1.0, np.max(np.abs(mixed)))).astype(np.float32)


def four_talker_noise(length, background_files, rng):
    """Combine equal-RMS recordings from four distinct training speakers."""
    babble = np.zeros(length, dtype=np.float32)
    for speaker in rng.choice(sorted(background_files), size=4, replace=False):
        files = background_files[speaker]
        pos = 0
        while pos < length:
            path = files[rng.integers(len(files))]
            clip, _ = load_audio(str(path))
            if not len(clip):
                raise ValueError(f"Empty background recording: {path}")
            count = min(len(clip), length - pos)
            start = rng.integers(len(clip) - count + 1)
            chunk = clip[start:start + count]
            level = rms(chunk)
            if level > 0:
                babble[pos:pos + count] += chunk / level
            pos += count
    return babble


def conditions(path, seed, background_files, *, root=DATASET_PATH, levels=SNR_LEVELS):
    wave, sr = load_audio(path.read_bytes())
    yield "original", clean_audio(wave, sr=sr), sr
    relative_path = path.relative_to(root).as_posix()
    digest = hashlib.sha256(f"{seed}:{relative_path}".encode()).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], "big"))
    low_pass = butter(2, 1200, fs=sr, output="sos")
    steady = sosfilt(low_pass, rng.standard_normal(len(wave))).astype(np.float32)
    babble = four_talker_noise(len(wave), background_files, rng)
    for kind, noise in (("steady", steady), ("babble", babble)):
        for db in levels:
            mixed = mix_at_snr(wave, noise, db)
            yield f"{kind}_{db}dB", clean_audio(mixed, sr=sr), sr


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("development", "test"), default="development")
    split = parser.parse_args().split
    calibration = json.loads((HERE / "login_development.json").read_text(encoding="utf-8"))
    groups = json.loads(SPLIT_FILE.read_text(encoding="utf-8"))
    seed = calibration["seed"]
    roster = [speaker for group in groups.values() for speaker in group]
    if len(roster) != len(set(roster)):
        raise ValueError("Speaker assignments overlap")
    enrollment, probes = make_trials(DATASET_PATH, groups[split], seed)
    manifest = {s: [p.relative_to(DATASET_PATH).as_posix() for p in paths] for s, paths in enrollment.items()}
    probe_counts = {s: len(paths) for s, paths in probes.items()}
    if split == "development" and (manifest != calibration["enrollment"] or probe_counts != calibration["probe_counts"]):
        raise ValueError("Development trials differ from the saved calibration run")
    if split == "test" and set(enrollment).intersection(calibration["enrollment"]):
        raise ValueError("Test speakers overlap the calibration enrollment")
    background_files = {s: sorted((DATASET_PATH / s).glob("*/*.wav"), key=lambda p: p.as_posix())
                        for s in groups["train"]}
    checkpoint = HERE / "model_weights_speaker_split.pth"
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != calibration["cnn_checkpoint_sha256"]:
        raise ValueError("CNN checkpoint differs from the calibration run")
    extractors = load_extractors(checkpoint)
    templates = {name: {s: [embed(p, fn) for p in paths] for s, paths in enrollment.items()}
                 for name, fn in extractors.items()}
    scores = defaultdict(lambda: defaultdict(list))
    labels = []
    for speaker, paths in probes.items():
        for path in paths:
            labels.extend(claim == speaker for claim in enrollment)
            for condition, audio, sr in conditions(path, seed, background_files):
                for name, fn in extractors.items():
                    vector = checked_embedding(audio, sr, fn, path)
                    scores[condition][name].extend(compute_similarity(v, vector) for v in templates[name].values())
        print(f"Scored all seven conditions for {speaker} ({len(paths)} probes)", flush=True)

    labels = np.asarray(labels)
    results = {}
    for condition, models in scores.items():
        results[condition] = {}
        for name, values in models.items():
            cutoffs = calibration["models"][name]
            results[condition][name] = {
                key: metrics(labels, np.asarray(values), cutoffs[key]["threshold"])
                for key in ("calibrated", "legacy_threshold", "app_threshold") if key in cutoffs
            }
    report = {
        "split": split, "seed": seed, "cnn_checkpoint_sha256": calibration["cnn_checkpoint_sha256"],
        "source": "login_development.json", "snr_db": SNR_LEVELS,
        "protocol": "Unmodified enrollment. The probe waveform receives added noise before silence trimming and normalization. SNR uses whole-clip RMS. The same noise realization is scaled to each SNR and shared by both models.",
        "steady": "Synthetic white noise passed through a 1.2 kHz second-order Butterworth low-pass filter.",
        "babble": "Four distinct training speakers per probe, with equal-RMS source segments.",
        "enrollment": manifest, "probe_counts": probe_counts, "genuine_trials_per_condition": int(labels.sum()),
        "impostor_trials_per_condition": int((~labels).sum()), "conditions": results,
    }
    output = HERE / ("login_test.json" if split == "test" else "noise_development.json")
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved {output}")


if __name__ == "__main__":
    main()

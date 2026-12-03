"""Adapt Resemblyzer's pretrained projection to noisy speech from the training speakers."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import resemblyzer
from resemblyzer import VoiceEncoder
from scipy.signal import butter, sosfilt
import torch
import torch.nn.functional as F

from ml.evaluate_noise import four_talker_noise, mix_at_snr
from ml.model import extract_embedding
from ml.preprocess import clean_audio, load_audio
from ml.speaker_splits import DATASET_PATH, SPLIT_FILE


HERE = Path(__file__).resolve().parent
CHECKPOINT = HERE / "resemblyzer_finetuned.pt"
SEED = 42
CLIPS_PER_SPEAKER = 24
EPOCHS = 16


def train(output):
    rng = np.random.default_rng(SEED)
    torch.manual_seed(SEED)
    roster = json.loads(SPLIT_FILE.read_text(encoding="utf-8"))
    speakers = roster["train"]
    if set(speakers).intersection(roster["development"] + roster["test"]):
        raise ValueError("Training IDs overlap the evaluation speakers")
    files = {s: sorted((DATASET_PATH / s).glob("*/*.wav"), key=lambda p: p.as_posix()) for s in speakers}
    encoder = VoiceEncoder(device="cpu").eval()
    encoder.requires_grad_(False)
    initial = encoder.linear.weight.detach().clone()
    # Capture the frozen LSTM output at the same partial-utterance boundaries used in login.
    hidden = []
    hook = encoder.linear.register_forward_pre_hook(lambda layer, inputs: hidden.append(inputs[0].detach()))
    features, labels, clean_targets = [], [], []
    low_pass = butter(2, 1200, fs=16000, output="sos")
    try:
        for label, speaker in enumerate(speakers):
            other_talkers = {s: paths for s, paths in files.items() if s != speaker}
            for index in rng.choice(len(files[speaker]), CLIPS_PER_SPEAKER, replace=False):
                wave, sr = load_audio(str(files[speaker][index]))
                # Bound the work per recording with a seeded contiguous six-second crop.
                length = min(len(wave), 6 * sr)
                start = rng.integers(len(wave) - length + 1)
                wave = wave[start:start + length]
                steady = sosfilt(low_pass, rng.standard_normal(length)).astype(np.float32)
                babble = four_talker_noise(length, other_talkers, rng)
                clean_target = None
                for sample in (wave, mix_at_snr(wave, steady, rng.uniform(0, 20)),
                               mix_at_snr(wave, babble, rng.uniform(0, 20))):
                    vector = extract_embedding(clean_audio(sample, sr=sr), sr, encoder=encoder)
                    if clean_target is None:
                        clean_target = torch.from_numpy(vector)
                    if not np.isfinite(vector).all() or len(hidden) != 1:
                        raise ValueError(f"Invalid training representation for {files[speaker][index]}")
                    features.append(hidden.pop())
                    labels.append(label)
                    clean_targets.append(clean_target)
            print(f"Prepared training speaker {label + 1}/{len(speakers)}", flush=True)
    finally:
        hook.remove()

    targets = torch.stack(clean_targets)
    labels = torch.tensor(labels)
    prototypes = F.normalize(torch.stack([targets[labels == i].mean(0) for i in range(len(speakers))]))
    encoder.linear.requires_grad_(True)
    optimizer = torch.optim.AdamW(encoder.linear.parameters(), lr=0.0003)
    losses = []
    for epoch in range(EPOCHS):
        total_loss = 0.0
        for indices in torch.randperm(len(labels)).split(64):
            # Sample one partial per clip so longer recordings get equal weight.
            batch = torch.stack([features[i][rng.integers(len(features[i]))] for i in indices.tolist()])
            predicted = F.normalize(encoder.linear(batch).relu())
            classification = F.cross_entropy(predicted @ prototypes.T / 0.07, labels[indices])
            consistency = (1 - (predicted * targets[indices]).sum(1)).mean()
            loss = classification + consistency
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(indices)
        losses.append(total_loss / len(labels))
        print(f"Epoch {epoch + 1}/{EPOCHS}: loss {losses[-1]:.5f}", flush=True)
    if not torch.isfinite(encoder.linear.weight).all() or torch.equal(initial, encoder.linear.weight):
        raise RuntimeError("Projection update failed")
    base_path = Path(resemblyzer.__file__).with_name("pretrained.pt")
    torch.save({"model_state": encoder.state_dict(), "training": {
        "base_sha256": hashlib.sha256(base_path.read_bytes()).hexdigest(),
        "trainable": ["linear.weight", "linear.bias"], "speakers": speakers, "seed": SEED,
        "clips_per_speaker": CLIPS_PER_SPEAKER, "training_views": len(labels), "epochs": EPOCHS,
        "epoch_losses": losses}}, output)
    print(f"Saved {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=CHECKPOINT)
    train(parser.parse_args().output)

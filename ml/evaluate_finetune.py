"""Calibrate on VoxCeleb development or apply the frozen thresholds to LibriSpeech test-clean."""

import argparse
from collections import defaultdict
from functools import partial
import hashlib
import json
from pathlib import Path
from random import Random

import numpy as np
import resemblyzer
from resemblyzer import VoiceEncoder

from ml.evaluate_login import checked_embedding, embed, make_trials, metrics
from ml.evaluate_noise import conditions
from ml.finetune_encoder import CHECKPOINT, HERE, SEED
from ml.model import compute_similarity, extract_embedding
from ml.speaker_splits import DATASET_PATH, SPLIT_FILE


MAX_FAR = 0.01
DEV_REPORT = HERE / "finetune_development.json"


def threshold_for_conditions(labels, scores, max_far):
    """Maximize pooled recall with a separate impostor budget in every condition."""
    floors = []
    for values in scores.values():
        impostors = np.sort(values[~labels])[::-1]
        allowed = int(np.floor(max_far * len(impostors)))
        floors.append(np.nextafter(impostors[allowed], np.inf))
    floor = max(floors)
    genuine = np.concatenate([v[labels] for v in scores.values()])
    accepted = genuine[genuine >= floor]
    return float(accepted.min() if len(accepted) else floor)


def external_trials(root):
    speakers = []
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        sizes = [len(list(ch.glob("*.flac"))) for ch in folder.iterdir() if ch.is_dir()]
        if sum(n > 0 for n in sizes) >= 2 and max(sizes) >= 3:
            speakers.append(folder.name)
    if len(speakers) < 2:
        raise ValueError("Expected a LibriSpeech test-clean folder with multi-chapter speakers")
    enrollment, probes = make_trials(root, speakers, SEED, suffix=".flac")
    rng = Random(SEED)
    return enrollment, {s: rng.sample(paths, min(len(paths), 12)) for s, paths in probes.items()}


def evaluate(external_root=None):
    groups = json.loads(SPLIT_FILE.read_text(encoding="utf-8"))
    split = "librispeech_test_clean" if external_root is not None else "voxceleb_development"
    base = Path(resemblyzer.__file__).with_name("pretrained.pt")
    hashes = {name: hashlib.sha256(path.read_bytes()).hexdigest()
              for name, path in (("pretrained", base), ("fine_tuned", CHECKPOINT))}
    if external_root is not None:
        frozen = json.loads(DEV_REPORT.read_text(encoding="utf-8"))
        if hashes != frozen["checkpoint_sha256"] or frozen["split"] != "voxceleb_development":
            raise ValueError("Checkpoints differ from the frozen development run")
        root = external_root
        enrollment, probes = external_trials(root)
    else:
        root = DATASET_PATH
        enrollment, probes = make_trials(root, groups["development"], SEED)
    background = {s: sorted((DATASET_PATH / s).glob("*/*.wav"), key=lambda p: p.as_posix()) for s in groups["train"]}
    if set(enrollment).intersection(background) or set(enrollment).intersection(groups["test"]):
        raise ValueError("Evaluation speaker IDs overlap a reserved group")
    encoders = {name: partial(extract_embedding, encoder=VoiceEncoder(device="cpu", weights_fpath=path).eval())
                for name, path in (("pretrained", base), ("fine_tuned", CHECKPOINT))}
    templates = {name: {s: [embed(p, fn) for p in paths] for s, paths in enrollment.items()}
                 for name, fn in encoders.items()}
    scores = {name: defaultdict(list) for name in encoders}
    labels = []
    for speaker, paths in probes.items():
        for path in paths:
            labels.extend(claim == speaker for claim in enrollment)
            for condition, audio, sr in conditions(path, SEED, background, root=root, levels=(10,)):
                for name, fn in encoders.items():
                    vec = checked_embedding(audio, sr, fn, path)
                    scores[name][condition].extend(compute_similarity(enrolled, vec)
                                                   for enrolled in templates[name].values())
        print(f"{split}: scored {speaker} ({len(paths)} probes)", flush=True)
    labels = np.asarray(labels)
    results = {}
    for name, by_condition in scores.items():
        by_condition = {k: np.asarray(v) for k, v in by_condition.items()}
        if external_root is None:
            cutoff = threshold_for_conditions(labels, by_condition, MAX_FAR)
        else:
            cutoff = frozen["models"][name]["threshold"]
        results[name] = {"threshold": cutoff, "conditions": {
            key: metrics(labels, v, cutoff) for key, v in by_condition.items()}}
    report = {
        "split": split, "seed": SEED, "checkpoint_sha256": hashes, "development_max_far_per_condition": MAX_FAR,
        "protocol": "One clean three-clip enrollment per speaker. Probe clips use separate videos or audiobook chapters. One threshold per model is calibrated on development across original, steady 10 dB and four-talker 10 dB conditions.",
        "enrollment": {s: [p.relative_to(root).as_posix() for p in ps] for s, ps in enrollment.items()},
        "probe_counts": {s: len(ps) for s, ps in probes.items()},
        "genuine_trials_per_condition": int(labels.sum()), "impostor_trials_per_condition": int((~labels).sum()),
        "models": results,
    }
    output = DEV_REPORT if external_root is None else HERE / "finetune_external.json"
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--librispeech-test-clean", type=Path, help="Folder containing the external speaker directories")
    evaluate(parser.parse_args().librispeech_test_clean)

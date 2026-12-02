"""Shared VoxCeleb speaker assignments for training and verification experiments."""

import json
import os
from pathlib import Path


SPLIT_FILE = Path(__file__).with_name("voxceleb1_splits.json")
_local_wav = Path(__file__).resolve().parents[1] / "Data" / "vox1_test_wav" / "wav"
_legacy_root = Path("D:/vox1_test_wav")
DATASET_PATH = Path(os.environ.get("VOXCELEB_WAV_DIR") or next(
    (p for p in (_local_wav, _legacy_root / "wav", _legacy_root) if p.is_dir()), _local_wav
))


def recordings_for_split(root, split, max_speakers, samples_per_speaker):
    """Return (recording path, class index) pairs from the fixed speaker list."""
    with SPLIT_FILE.open(encoding="utf-8") as source:
        groups = json.load(source)
    speaker_ids = [speaker for group in groups.values() for speaker in group]
    if len(speaker_ids) != len(set(speaker_ids)):
        raise ValueError(f"Duplicate speaker ID in {SPLIT_FILE}")
    if max_speakers < 2 or samples_per_speaker < 2:
        raise ValueError("Select at least two speakers and two recordings per speaker.")

    selected = groups[split][:max_speakers]
    items = []
    for label, speaker in enumerate(selected):
        directory = Path(root) / speaker
        files = sorted(directory.rglob("*.wav"))[:samples_per_speaker]
        if len(files) < 2:
            raise ValueError(f"Expected at least two WAV recordings in {directory}")
        items.extend((str(path), label) for path in files)
    return items, len(selected)

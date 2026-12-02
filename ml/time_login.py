"""Time warm HTTP voice-login requests to a local instance with a temporary database."""

import argparse
import hashlib
import json
import logging
import os
from pathlib import Path
import platform
from random import Random
import secrets
from tempfile import TemporaryDirectory
from threading import Thread
from time import perf_counter
from unittest.mock import patch

import numpy as np
import requests
import torch
from werkzeug.serving import make_server

import database
import voice
from ml.evaluate_login import load_extractors, make_trials
from ml.speaker_splits import DATASET_PATH, SPLIT_FILE
from voice import SIMILARITY_THRESHOLD


def measure(base_url, enrollment, probes, model_name, threshold):
    rng = Random(42)
    schedule = []
    for speaker, paths in enrollment.items():
        password = secrets.token_urlsafe(24)
        with requests.Session() as client:
            registered = client.post(f"{base_url}/register", data={
                "username": speaker, "password": password, "confirm_password": password,
            }, allow_redirects=False, timeout=30)
            if registered.status_code != 302:
                raise RuntimeError(f"Could not register benchmark account {speaker}")
            for count, path in enumerate(paths, 1):
                response = client.post(f"{base_url}/voice/enroll",
                                       files={"audio": (path.name, path.read_bytes(), "audio/wav")}, timeout=60)
                response.raise_for_status()
                if response.json().get("samples_count") != count:
                    raise RuntimeError(f"Enrollment failed for {speaker}")
        schedule.extend((speaker, path) for path in rng.sample(probes[speaker], 10))
    rng.shuffle(schedule)

    elapsed = []
    matched = 0
    phrase_rejections = 0
    audio_rejections = 0
    for speaker, path in schedule:
        files = {"audio": (path.name, path.read_bytes(), "audio/wav")}
        with requests.Session() as client:
            challenge = client.post(f"{base_url}/voice/challenge", data={"username": speaker}, timeout=30)
            challenge.raise_for_status()
            fields = {"username": speaker, "challenge_id": challenge.json()["challenge_id"]}
            start = perf_counter()
            response = client.post(f"{base_url}/voice/verify", data=fields, files=files, timeout=60)
            decision = response.json()
            elapsed.append((perf_counter() - start) * 1000)
        if response.status_code == 401 and decision.get("reason") == "phrase_mismatch":
            phrase_rejections += 1
            continue
        if response.status_code == 400 and decision.get("reason") == "invalid_audio":
            audio_rejections += 1
            continue
        response.raise_for_status()
        if not decision.get("success") or decision.get("threshold") != threshold:
            raise RuntimeError("Request did not return a voice verification decision")
        matched += int(decision["logged_in"])
    return {
        "method": "Unprompted VoxCeleb recordings submitted against fresh spoken challenges. Local multipart upload through JSON decision, excluding challenge issuance. Phrase mismatches end before embedding. Temporary SQLite and test-only rate limiting disabled.",
        "model": model_name, "threshold": threshold, "split": "test",
        "seed": 42, "probes_per_speaker": 10, "requests": len(elapsed), "accepted": matched,
        "phrase_rejections": phrase_rejections, "audio_rejections": audio_rejections,
        "speaker_checks": len(elapsed) - phrase_rejections - audio_rejections,
        "median_ms": float(np.median(elapsed)), "p95_ms": float(np.percentile(elapsed, 95)),
        "python": platform.python_version(), "platform": platform.platform(),
        "torch": str(torch.__version__), "torch_threads": torch.get_num_threads(),
    }


def time_model(enrollment, probes, model_name, extractor, threshold):
    with TemporaryDirectory() as folder, patch.object(database, "DB_NAME", str(Path(folder) / "benchmark.db")), \
            patch.dict(os.environ, {"SECRET_KEY": secrets.token_hex(32)}), \
            patch.multiple(voice, extract_embedding=extractor, SIMILARITY_THRESHOLD=threshold):
        from app import create_app

        app = create_app({"TESTING": True, "RATELIMIT_ENABLED": False})
        with make_server("127.0.0.1", 0, app) as server:
            worker = Thread(target=server.serve_forever)
            worker.start()
            try:
                return measure(f"http://127.0.0.1:{server.server_port}", enrollment, probes, model_name, threshold)
            finally:
                server.shutdown()
                worker.join()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare-models", action="store_true",
                        help="Benchmark both encoders using their frozen development thresholds.")
    args = parser.parse_args()
    groups = json.loads(SPLIT_FILE.read_text(encoding="utf-8"))
    enrollment, probes = make_trials(DATASET_PATH, groups["test"], 42)
    logging.getLogger("werkzeug").setLevel(logging.ERROR)
    if args.compare_models:
        calibration = json.loads(Path(__file__).with_name("login_development.json").read_text(encoding="utf-8"))
        checkpoint = Path(__file__).with_name("model_weights_speaker_split.pth")
        digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        if digest != calibration["cnn_checkpoint_sha256"]:
            raise ValueError("CNN checkpoint differs from the calibration run")
        report = {"cnn_checkpoint_sha256": digest, "models": {}}
        for name, extractor in load_extractors(checkpoint).items():
            threshold = calibration["models"][name]["calibrated"]["threshold"]
            report["models"][name] = time_model(enrollment, probes, name, extractor, threshold)
        output = Path(__file__).with_name("challenge_model_latency.json")
    else:
        report = time_model(enrollment, probes, "resemblyzer", voice.extract_embedding, SIMILARITY_THRESHOLD)
        output = Path(__file__).with_name("challenge_login_latency.json")
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

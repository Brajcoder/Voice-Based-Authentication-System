"""
Comprehensive automated tests for Tasks 16-20:
- Task 16: Frontend & Backend Voice Login (/verify, /voice/verify, upload validation, session)
- Task 17: Three-Attempt Voice Failure -> Password Fallback (email/username, reset, protected routes)
- Task 18: EER Evaluation (FAR, FRR, EER, Confusion Matrix, Matplotlib plots, /evaluation)
- Task 19: ECAPA-TDNN Integration & CNN vs ECAPA-TDNN Comparison (/comparison)
- Task 20: UI/Navigation & Documentation sanity checks
"""

import io
import os
import glob
import wave
import numpy as np
import pytest
import soundfile as sf

import database
from app import create_app
from ml.model import (
    extract_embedding_cnn,
    extract_embedding_ecapa,
    compute_similarity,
    get_models_status,
)
from ml.evaluate import (
    compute_eer,
    compute_threshold_sweep,
    generate_eer_plots,
    generate_comparison_plots,
    resolve_dataset_path,
    load_saved_evaluation_results,
    load_saved_comparison_results,
)


def _make_wav_bytes(signal: np.ndarray, sr: int = 16000) -> bytes:
    """Encode a 1D float32 signal into 16-bit PCM WAV bytes."""
    clipped = np.clip(signal, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype(np.int16)
    bio = io.BytesIO()
    with wave.open(bio, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return bio.getvalue()


def _get_two_speaker_wav_bytes() -> tuple[bytes, bytes, bytes]:
    """
    Return (speaker1_enroll_wav, speaker1_verify_wav, speaker2_impostor_wav)
    using real human speech from data/eval_dataset if available, else distinct synthetic signals.
    """
    try:
        ds_path, _ = resolve_dataset_path()
        speakers = sorted(
            d for d in os.listdir(ds_path)
            if os.path.isdir(os.path.join(ds_path, d))
        )
        if len(speakers) >= 2:
            spk1_files = sorted(glob.glob(os.path.join(ds_path, speakers[0], "**", "*.*"), recursive=True))
            spk2_files = sorted(glob.glob(os.path.join(ds_path, speakers[1], "**", "*.*"), recursive=True))
            spk1_audio = [f for f in spk1_files if f.endswith((".wav", ".flac"))]
            spk2_audio = [f for f in spk2_files if f.endswith((".wav", ".flac"))]
            if len(spk1_audio) >= 2 and len(spk2_audio) >= 1:
                s1_a, sr1 = sf.read(spk1_audio[0], dtype="float32")
                s1_b, sr2 = sf.read(spk1_audio[1], dtype="float32")
                s2_a, sr3 = sf.read(spk2_audio[0], dtype="float32")
                return (
                    _make_wav_bytes(s1_a[: sr1 * 3], sr1),
                    _make_wav_bytes(s1_b[: sr2 * 3], sr2),
                    _make_wav_bytes(s2_a[: sr3 * 3], sr3),
                )
    except Exception:
        pass

    sr = 16000
    t = np.linspace(0, 1.5, int(sr * 1.5), endpoint=False, dtype=np.float32)
    s1_a = 0.4 * np.sin(2 * np.pi * 160 * t) + 0.2 * np.sin(2 * np.pi * 320 * t)
    s1_b = 0.4 * np.sin(2 * np.pi * 161 * t) + 0.2 * np.sin(2 * np.pi * 322 * t)
    s2_a = 0.4 * np.sin(2 * np.pi * 490 * t) + 0.2 * np.sin(2 * np.pi * 980 * t)
    return _make_wav_bytes(s1_a, sr), _make_wav_bytes(s1_b, sr), _make_wav_bytes(s2_a, sr)


@pytest.fixture
def client(tmp_path, monkeypatch):
    """Create an isolated Flask test client backed by a temporary SQLite DB."""
    db_file = tmp_path / "test_voice_auth.db"
    monkeypatch.setattr(database, "get_db_path", lambda: str(db_file))

    app = create_app({
        "TESTING": True,
        "SECRET_KEY": "pytest-secret-key-do-not-use-in-prod",
        "RATELIMIT_ENABLED": False,
    })
    with app.test_client() as test_client:
        yield test_client


def _register_and_enroll(client, username="alice", email="alice@example.com", password="Password123!", enroll_wav=None):
    resp = client.post(
        "/register",
        data={
            "username": username,
            "email": email,
            "password": password,
            "confirm_password": password,
        },
        follow_redirects=False,
    )
    assert resp.status_code == 302
    assert "/dashboard" in resp.location

    if enroll_wav is not None:
        eresp = client.post(
            "/voice/enroll",
            data={"audio": (io.BytesIO(enroll_wav), "enroll.wav")},
            content_type="multipart/form-data",
        )
        assert eresp.status_code == 200
        assert eresp.get_json()["success"] is True

    client.get("/logout")


def test_task16_ui_and_upload_validation(client):
    """Task 16: Login page controls, MediaRecorder script, challenge API, and upload validation."""
    login_page = client.get("/login")
    assert login_page.status_code == 200
    html = login_page.get_data(as_text=True)
    assert "Start Recording" in html
    assert "Stop Recording" in html
    assert "Retry Recording" in html
    assert "Verify Voice" in html

    recorder_js = client.get("/static/recorder.js").get_data(as_text=True)
    assert "MediaRecorder" in recorder_js

    chal = client.get("/voice/challenge")
    assert chal.status_code == 200
    assert chal.get_json()["phrase"]

    # Register & enroll a user so validation reaches audio checks
    s1_a, _, _ = _get_two_speaker_wav_bytes()
    _register_and_enroll(client, enroll_wav=s1_a)

    # Empty audio payload
    r_empty = client.post(
        "/verify",
        data={"username": "alice", "audio": (io.BytesIO(b"short"), "bad.wav")},
        content_type="multipart/form-data",
    )
    assert r_empty.status_code == 400

    # Unsupported extension
    r_ext = client.post(
        "/verify",
        data={"username": "alice", "audio": (io.BytesIO(b"x" * 200), "bad.txt")},
        content_type="multipart/form-data",
    )
    assert r_ext.status_code == 400


def test_task16_voice_login_success_and_session(client):
    """Task 16: Successful voice verification authenticates user and creates session."""
    s1_a, s1_b, _ = _get_two_speaker_wav_bytes()
    _register_and_enroll(client, username="alice", email="alice@example.com", enroll_wav=s1_a)

    resp = client.post(
        "/verify",
        data={"username": "alice", "audio": (io.BytesIO(s1_b), "login.wav")},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["success"] is True
    assert data["authenticated"] is True
    assert data["matched"] is True
    assert data["redirect_url"] == "/dashboard"

    # Protected dashboard is now accessible via authenticated session
    dash = client.get("/dashboard")
    assert dash.status_code == 200
    assert "alice" in dash.get_data(as_text=True)


def test_task17_three_failed_attempts_fallback_and_reset(client):
    """
    Task 17: 3 failed voice attempts trigger password fallback redirect, persist across
    page refresh, support email/username password login, and reset fail counter.
    """
    s1_a, _, s2_impostor = _get_two_speaker_wav_bytes()
    _register_and_enroll(client, username="bob", email="bob@example.com", password="SecretPassword!", enroll_wav=s1_a)

    # Attempt 1
    r1 = client.post("/verify", data={"username": "bob", "audio": (io.BytesIO(s2_impostor), "imp1.wav")}, content_type="multipart/form-data")
    d1 = r1.get_json()
    assert r1.status_code == 200
    assert d1["authenticated"] is False
    assert d1["fail_count"] == 1
    assert d1["attempts_remaining"] == 2
    assert d1["fallback_required"] is False

    # Attempt 2
    r2 = client.post("/verify", data={"username": "bob", "audio": (io.BytesIO(s2_impostor), "imp2.wav")}, content_type="multipart/form-data")
    d2 = r2.get_json()
    assert r2.status_code == 200
    assert d2["authenticated"] is False
    assert d2["fail_count"] == 2
    assert d2["attempts_remaining"] == 1
    assert d2["fallback_required"] is False

    # Attempt 3 -> triggers fallback
    r3 = client.post("/verify", data={"username": "bob", "audio": (io.BytesIO(s2_impostor), "imp3.wav")}, content_type="multipart/form-data")
    d3 = r3.get_json()
    assert r3.status_code == 200
    assert d3["authenticated"] is False
    assert d3["fail_count"] == 3
    assert d3["attempts_remaining"] == 0
    assert d3["fallback_required"] is True
    assert "You have exceeded 3 failed voice authentication attempts. Please log in using your password." in d3["message"]
    assert "/password-login" in d3["fallback_url"]

    # Refreshing page / retrying voice login still enforces fallback (HTTP 403)
    r4 = client.post("/verify", data={"username": "bob", "audio": (io.BytesIO(s1_a), "retry.wav")}, content_type="multipart/form-data")
    assert r4.status_code == 403
    assert r4.get_json()["fallback_required"] is True

    login_reload = client.get("/login")
    assert "You have exceeded 3 failed voice authentication attempts" in login_reload.get_data(as_text=True)

    # Protected routes blocked while unauthenticated
    assert client.get("/dashboard").status_code == 302
    assert client.get("/evaluation").status_code == 302
    assert client.get("/comparison").status_code == 302

    # Wrong password rejected
    bad_pwd = client.post("/password-login", data={"identifier": "bob@example.com", "password": "WrongPassword"})
    assert bad_pwd.status_code == 200
    assert "Invalid username/email or password." in bad_pwd.get_data(as_text=True)

    # Correct email + password succeeds, redirects to dashboard, and resets fail count
    good_pwd = client.post("/password-login", data={"identifier": "bob@example.com", "password": "SecretPassword!"}, follow_redirects=False)
    assert good_pwd.status_code == 302
    assert "/dashboard" in good_pwd.location

    status = client.get("/voice/status").get_json()
    assert status["fail_count"] == 0
    assert status["fallback_required"] is False


def test_task18_and_19_ml_models_eer_and_plots(tmp_path):
    """Tasks 18 & 19: Verify CNN & ECAPA-TDNN embeddings, EER math, and Matplotlib plots."""
    status = get_models_status()
    assert status["cnn"]["loaded"] is True
    assert status["cnn"]["trained"] is True
    assert status["ecapa_tdnn"]["loaded"] is True

    sr = 16000
    t = np.linspace(0, 1.2, int(sr * 1.2), endpoint=False, dtype=np.float32)
    sig = 0.3 * np.sin(2 * np.pi * 220 * t)
    emb_cnn = extract_embedding_cnn(sig, sr)
    emb_ecapa = extract_embedding_ecapa(sig, sr)
    assert emb_cnn.shape == (128,)
    assert emb_ecapa.shape == (192,)
    assert np.isclose(np.linalg.norm(emb_cnn), 1.0, atol=1e-3)
    assert np.isclose(np.linalg.norm(emb_ecapa), 1.0, atol=1e-3)

    # Verify EER computation & plot generation on synthetic separable scores
    y_true = np.array([1] * 25 + [0] * 75, dtype=np.int32)
    y_scores = np.concatenate([
        np.linspace(0.65, 0.95, 25),
        np.linspace(0.10, 0.55, 75),
    ]).astype(np.float32)
    eer, thresh, auc, fpr, tpr = compute_eer(y_true, y_scores)
    assert 0.0 <= eer <= 0.05
    assert auc > 0.98
    sweep = compute_threshold_sweep(y_true, y_scores, num_thresholds=50)
    assert len(sweep["thresholds"]) == 50

    dummy_result = {
        "model_name": "TestModel",
        "eer_percent": round(eer * 100, 2),
        "eer_threshold": round(thresh, 4),
        "auc_roc": round(auc, 4),
        "accuracy": 99.0,
        "precision": 98.0,
        "recall": 99.0,
        "f1_score": 98.5,
        "far_percent": 1.0,
        "frr_percent": 1.0,
        "ms_per_sample": 12.5,
        "confusion_matrix": {"tn": 74, "fp": 1, "fn": 0, "tp": 25, "matrix": [[74, 1], [0, 25]]},
        "threshold_sweep": sweep,
        "roc": {"fpr": fpr.tolist(), "tpr": tpr.tolist()},
    }
    plots = generate_eer_plots(dummy_result, output_dir=str(tmp_path))
    assert len(plots) == 5
    for fname in plots.values():
        fpath = tmp_path / fname
        assert fpath.exists() and fpath.stat().st_size > 1000

    comp_plots = generate_comparison_plots(dummy_result, dummy_result, output_dir=str(tmp_path))
    assert len(comp_plots) == 4
    for fname in comp_plots.values():
        fpath = tmp_path / fname
        assert fpath.exists() and fpath.stat().st_size > 1000


def test_task18_19_dashboards_render_when_authenticated(client):
    """Tasks 18 & 19: Evaluation and Comparison dashboards render saved results cleanly."""
    _register_and_enroll(client, username="researcher", email="res@example.com", password="Password123!")
    client.post("/password-login", data={"identifier": "researcher", "password": "Password123!"})

    eval_page = client.get("/evaluation")
    assert eval_page.status_code == 200
    assert "Equal Error Rate" in eval_page.get_data(as_text=True)

    comp_page = client.get("/comparison")
    assert comp_page.status_code == 200
    assert "ECAPA-TDNN" in comp_page.get_data(as_text=True)

    if load_saved_evaluation_results() is not None:
        api_eval = client.get("/api/evaluate/results")
        assert api_eval.status_code == 200
        assert api_eval.get_json()["success"] is True

    if load_saved_comparison_results() is not None:
        api_comp = client.get("/api/comparison/results")
        assert api_comp.status_code == 200
        assert api_comp.get_json()["success"] is True

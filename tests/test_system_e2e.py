import io
import os
import unittest
from unittest.mock import patch

from dotenv import load_dotenv
import numpy as np
import soundfile as sf
from sqlalchemy import text

load_dotenv()
os.environ.setdefault("SECRET_KEY", "e2e-import-secret")
from app import create_app
import database
from ml.antispoof import check_liveness_and_spoof
from ml.hybrid_model import extract_embedding_hybrid, get_hybrid_model
from ml.preprocess import _ACTIVE_TEMP_FILES, analyze_audio_quality, reduce_noise, segment_speech
import voice


def _make_speech_like_wav(duration_sec: float = 2.0, sr: int = 16000) -> bytes:
    """Synthesize a multi-harmonic modulated signal that passes energy/flux checks."""
    t = np.linspace(0, duration_sec, int(sr * duration_sec), endpoint=False, dtype=np.float32)
    env = 0.5 + 0.5 * np.sin(2 * np.pi * 3.0 * t)
    sig = env * (
        0.35 * np.sin(2 * np.pi * 180.0 * t)
        + 0.20 * np.sin(2 * np.pi * 540.0 * t)
        + 0.10 * np.sin(2 * np.pi * 1400.0 * t)
        + 0.05 * np.sin(2 * np.pi * 6800.0 * t)
    )
    buf = io.BytesIO()
    sf.write(buf, sig.astype(np.float32), sr, format="WAV")
    return buf.getvalue()


class SystemEndToEndTests(unittest.TestCase):
    def setUp(self):
        self.username = "__test_e2e_alice__"
        self.app = create_app({"TESTING": True, "SECRET_KEY": "e2e-test-secret", "RATELIMIT_ENABLED": False})
        self.client = self.app.test_client()
        self.wav_bytes = _make_speech_like_wav()
        self.emb = np.ones(256, dtype=np.float32) / 16.0
        self.addCleanup(self._cleanup_pg)
        self._cleanup_pg()

    def _cleanup_pg(self):
        with database._get_engine().begin() as conn:
            row = conn.execute(text("SELECT id FROM users WHERE username = :u"), {"u": self.username}).fetchone()
            if row:
                conn.execute(text("DELETE FROM voice_challenges WHERE subject = :s"), {"s": f"user/{row[0]}"})
            conn.execute(text("DELETE FROM auth_logs WHERE username = :u"), {"u": self.username})
            conn.execute(text("DELETE FROM users WHERE username = :u"), {"u": self.username})

    def _register_and_login(self, username=None, password="password123"):
        uname = username or self.username
        resp = self.client.post(
            "/register",
            data={"username": uname, "password": password, "confirm_password": password},
            follow_redirects=False,
        )
        self.assertEqual(resp.status_code, 302)
        return resp

    def test_security_config_and_auth_lifecycle(self):
        self.assertTrue(self.app.config["SESSION_COOKIE_HTTPONLY"])
        self.assertEqual(self.app.config["SESSION_COOKIE_SAMESITE"], "Lax")
        self._register_and_login()
        dash = self.client.get("/dashboard")
        self.assertEqual(dash.status_code, 200)
        self.client.get("/logout")
        self.assertEqual(self.client.get("/dashboard").status_code, 302)

    def test_audio_processing_and_hybrid_inference(self):
        sig, sr = sf.read(io.BytesIO(self.wav_bytes), dtype="float32")
        denoised = reduce_noise(sig, sr=sr)
        self.assertEqual(len(denoised), len(sig))
        segments = segment_speech(sig, sr=sr)
        self.assertGreaterEqual(len(segments), 1)
        quality = analyze_audio_quality(sig, sr=sr)
        self.assertGreater(quality["duration_sec"], 1.5)
        self.assertEqual(len(_ACTIVE_TEMP_FILES), 0)

        liveness = check_liveness_and_spoof(sig, sr=sr)
        self.assertIn("spoof_score", liveness)
        self.assertTrue(liveness["passed"])

        # Static flat tone should be flagged as elevated risk
        flat = np.ones(sr * 2, dtype=np.float32) * 0.2
        flat_res = check_liveness_and_spoof(flat, sr=sr)
        self.assertGreaterEqual(flat_res["spoof_score"], 0.45)
        self.assertNotEqual(flat_res["risk_level"], "low")

        # Broadband static noise should fail liveness
        noise = np.random.default_rng(42).uniform(-0.3, 0.3, sr * 2).astype(np.float32)
        noise_res = check_liveness_and_spoof(noise, sr=sr)
        self.assertFalse(noise_res["passed"])

        model = get_hybrid_model()
        hybrid_vec = extract_embedding_hybrid(sig, sr=sr, model=model)
        self.assertEqual(hybrid_vec.shape, (128,))
        self.assertAlmostEqual(float(np.linalg.norm(hybrid_vec)), 1.0, places=4)

    def test_enroll_analyze_verify_history_and_evaluation_apis(self):
        self._register_and_login()

        # Analyze endpoint
        analyze_resp = self.client.post(
            "/voice/analyze",
            data={"audio": (io.BytesIO(self.wav_bytes), "sample.wav")},
        )
        self.assertEqual(analyze_resp.status_code, 200)
        self.assertTrue(analyze_resp.json["success"])

        # Enroll endpoint
        with patch.object(voice, "extract_embedding", return_value=self.emb):
            enroll_resp = self.client.post(
                "/voice/enroll",
                data={"audio": (io.BytesIO(self.wav_bytes), "enroll.wav")},
            )
        self.assertEqual(enroll_resp.status_code, 200)
        self.assertEqual(enroll_resp.json["samples_count"], 1)
        self.assertIn("quality", enroll_resp.json)

        # Verify endpoint (success)
        ch = self.client.post("/voice/challenge").json
        with patch.object(voice, "recognize_digits", return_value=ch["phrase"]), \
                patch.object(voice, "extract_embedding", return_value=self.emb), \
                patch.object(voice, "compute_similarity", return_value=0.90):
            ver_ok = self.client.post(
                "/voice/verify",
                data={"challenge_id": ch["challenge_id"], "audio": (io.BytesIO(self.wav_bytes), "ver.wav")},
            )
        self.assertEqual(ver_ok.status_code, 200)
        self.assertTrue(ver_ok.json["matched"])
        self.assertTrue(ver_ok.json["checks"]["phrase"]["passed"])
        self.assertTrue(ver_ok.json["checks"]["antispoof"]["passed"])
        self.assertTrue(ver_ok.json["checks"]["speaker"]["passed"])

        # History & Evaluation endpoints
        hist = self.client.get("/voice/history")
        self.assertEqual(hist.status_code, 200)
        self.assertGreaterEqual(len(hist.json["events"]), 3)

        ev = self.client.get("/voice/evaluation")
        self.assertEqual(ev.status_code, 200)
        self.assertIn("development", ev.json["reports"])
        self.assertIn("hybrid", ev.json["reports"])

        # Reset & re-enroll check
        rst = self.client.post("/voice/reset")
        self.assertEqual(rst.status_code, 200)
        status = self.client.get("/voice/status").json
        self.assertFalse(status["enrolled"])

    def test_sqlalchemy_url_normalization_and_engine(self):
        self.assertEqual(
            database.normalize_database_url("postgresql://u:p@host:5432/postgres"),
            "postgresql+psycopg://u:p@host:5432/postgres",
        )
        self.assertEqual(
            database.normalize_database_url("postgres://u:p@host:5432/postgres"),
            "postgresql+psycopg://u:p@host:5432/postgres",
        )
        engine = database.get_sqlalchemy_engine()
        self.assertEqual(engine.dialect.name, "postgresql")

        import time
        from sqlalchemy.orm import Session
        from models import AuthLog, Base, User, VoiceChallenge

        Base.metadata.create_all(bind=engine)
        orm_uname = "__test_orm_user__"
        try:
            with Session(engine) as s:
                u = User(username=orm_uname, password_hash="hash")
                s.add(u)
                s.commit()
                s.refresh(u)
                s.add(VoiceChallenge(owner="__orm_o1__", subject=f"user/{u.id}", token="t1", phrase="one two three four five six", expires_at=int(time.time()) + 60))
                s.add(AuthLog(user_id=u.id, username=u.username, event_type="orm_test", success=1, score=0.91))
                s.commit()
                self.assertGreaterEqual(s.query(User).filter_by(username=orm_uname).count(), 1)
                self.assertGreaterEqual(s.query(VoiceChallenge).filter_by(owner="__orm_o1__").count(), 1)
                self.assertGreaterEqual(s.query(AuthLog).filter_by(username=orm_uname).count(), 1)
        finally:
            with engine.begin() as conn:
                conn.execute(text("DELETE FROM voice_challenges WHERE owner = '__orm_o1__'"))
                conn.execute(text("DELETE FROM auth_logs WHERE username = :u"), {"u": orm_uname})
                conn.execute(text("DELETE FROM users WHERE username = :u"), {"u": orm_uname})
            engine.dispose()

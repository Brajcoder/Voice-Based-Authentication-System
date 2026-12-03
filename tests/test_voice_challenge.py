import io
import json
import os
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from dotenv import load_dotenv
from flask import Flask
import numpy as np
import soundfile as sf
from sqlalchemy import text

load_dotenv()

import database
from extensions import limiter
import voice


class SpokenChallengeTests(unittest.TestCase):
    def setUp(self):
        self.app = Flask(__name__)
        self.app.config.update(TESTING=True, SECRET_KEY="test", RATELIMIT_ENABLED=False)
        database.init_db(self.app)
        limiter.init_app(self.app)
        self.app.register_blueprint(voice.voice_bp)
        self.client = self.app.test_client()
        self.vector = np.ones(256, dtype=np.float32) / 16
        self.username = "__test_challenge_speaker__"
        self.addCleanup(self._cleanup_pg)
        self._cleanup_pg()
        self.user = database.create_user(self.username, "unused")
        database.save_voice_embedding(self.user, voice.embedding_to_bytes(self.vector))

    def _cleanup_pg(self):
        with database._get_engine().begin() as conn:
            conn.execute(text("DELETE FROM voice_challenges WHERE owner = 'owner' OR subject LIKE :s"), {"s": f"%{self.username}%"})
            if hasattr(self, "user") and self.user:
                conn.execute(text("DELETE FROM voice_challenges WHERE subject = :sub"), {"sub": f"user/{self.user}"})
            conn.execute(text("DELETE FROM auth_logs WHERE username = :u"), {"u": self.username})
            conn.execute(text("DELETE FROM users WHERE username = :u"), {"u": self.username})

    def challenge(self):
        result = self.client.post("/voice/challenge", data={"username": self.username})
        self.assertEqual(result.status_code, 200)
        self.assertEqual(len(result.json["phrase"].split()), 6)
        self.assertEqual(result.headers["Cache-Control"], "no-store")
        return result.json

    def submit(self, challenge, username=None, client=None):
        audio = io.BytesIO()
        sf.write(audio, np.ones(32000, dtype=np.float32) / 10, 16000, format="WAV")
        audio.seek(0)
        return (client or self.client).post("/voice/verify", data={
            "username": username or self.username, "challenge_id": challenge["challenge_id"], "audio": (audio, "test.wav")})

    def test_replacement_binding_and_expiry(self):
        old, current = self.challenge(), self.challenge()
        self.assertEqual(self.submit(old).status_code, 400)
        self.assertEqual(self.submit(current, username="other").status_code, 400)
        self.assertEqual(self.submit(current, client=self.app.test_client()).status_code, 400)
        with database._get_engine().begin() as conn:
            conn.execute(text("UPDATE voice_challenges SET expires_at=0 WHERE token = :t"), {"t": current["challenge_id"]})
        self.assertEqual(self.submit(current).status_code, 400)

    def test_wrong_words_consume_attempt_before_speaker_scoring(self):
        challenge = self.challenge()
        with patch.object(voice, "recognize_digits", return_value=""), patch.object(voice, "extract_embedding") as enc:
            self.assertEqual(self.submit(challenge).status_code, 401)
            self.assertEqual(self.submit(challenge).status_code, 400)
            enc.assert_not_called()
        with self.client.session_transaction() as session:
            self.assertNotIn("user_id", session)

    def test_only_one_consumer_wins(self):
        with self.app.app_context():
            database.store_challenge("owner", "subject", "token", "test phrase", 90)
        def take(_):
            with self.app.app_context():
                return database.consume_challenge("owner", "subject", "token")
        with ThreadPoolExecutor(max_workers=2) as pool:
            self.assertCountEqual(pool.map(take, range(2)), ["test phrase", None])

    def test_threshold_and_correct_phrase_required(self):
        root = Path(__file__).resolve().parents[1]
        report = json.loads((root / "ml/login_development.json").read_text())
        cutoff = report["models"]["resemblyzer"]["calibrated"]["threshold"]
        self.assertEqual(voice.SIMILARITY_THRESHOLD, cutoff)
        for score, expected in [(0.72, False), (cutoff, True)]:
            challenge = self.challenge()
            with patch.object(voice, "recognize_digits", return_value=challenge["phrase"]), \
                    patch.object(voice, "extract_embedding", return_value=self.vector), \
                    patch.object(voice, "compute_similarity", return_value=score):
                self.assertEqual(self.submit(challenge).json["logged_in"], expected)
            with self.client.session_transaction() as session:
                self.assertEqual(session.get("user_id") == self.user, expected)

    def test_recognizer_failure_and_dashboard_binding(self):
        login = self.challenge()
        with self.client.session_transaction() as session:
            session["user_id"] = self.user
        self.assertEqual(self.submit(login).status_code, 400)
        dashboard = self.challenge()
        with patch.object(voice, "recognize_digits", side_effect=RuntimeError("unavailable")), \
                self.assertLogs(self.app.name, level="ERROR"):
            self.assertEqual(self.submit(dashboard).status_code, 503)
        self.assertEqual(self.submit(dashboard).status_code, 400)

    def test_spoken_digits_normalized_and_cleaned_audio_passed_to_asr(self):
        challenge = self.challenge()
        seen_peaks = []

        def fake_asr(sig):
            seen_peaks.append(float(np.max(np.abs(sig))))
            return f"  {challenge['phrase'].upper().replace(' ', '   ')}  "

        with patch.object(voice, "recognize_digits", side_effect=fake_asr), \
                patch.object(voice, "extract_embedding", return_value=self.vector), \
                patch.object(voice, "compute_similarity", return_value=voice.SIMILARITY_THRESHOLD):
            resp = self.submit(challenge)
        self.assertEqual(resp.status_code, 200)
        self.assertTrue(resp.json["logged_in"])
        self.assertEqual(len(seen_peaks), 1)
        self.assertAlmostEqual(seen_peaks[0], 0.95, places=4)

    def test_single_digit_asr_error_tolerated_and_multiple_errors_rejected(self):
        challenge = self.challenge()
        words = challenge["phrase"].split()
        alt = "one" if words[0] != "one" else "two"
        one_off = " ".join([alt] + words[1:])
        two_off = " ".join([alt, alt] + words[2:])

        with patch.object(voice, "recognize_digits", return_value=one_off), \
                patch.object(voice, "extract_embedding", return_value=self.vector), \
                patch.object(voice, "compute_similarity", return_value=voice.SIMILARITY_THRESHOLD):
            ok_resp = self.submit(challenge)
        self.assertEqual(ok_resp.status_code, 200)
        self.assertTrue(ok_resp.json["logged_in"])

        challenge2 = self.challenge()
        words2 = challenge2["phrase"].split()
        alt2 = "one" if words2[0] != "one" else "two"
        alt3 = "three" if words2[1] != "three" else "four"
        two_off = " ".join([alt2, alt3] + words2[2:])
        with patch.object(voice, "recognize_digits", return_value=two_off), \
                patch.object(voice, "extract_embedding") as enc:
            fail_resp = self.submit(challenge2)
        self.assertEqual(fail_resp.status_code, 401)
        self.assertEqual(fail_resp.json["heard"], two_off)
        enc.assert_not_called()

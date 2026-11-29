"""End-to-end ML pipeline checks.

These tests are skipped automatically when the optional ML dependencies are not
installed, so the pure NumPy tests can still run in a light environment.
"""

import importlib.util
import io
import os
import tempfile
import unittest

import numpy as np

ML_DEPS_AVAILABLE = all(
    importlib.util.find_spec(name) is not None
    for name in ("torch", "librosa", "soundfile")
)


def make_tone(duration: float = 1.2, sr: int = 16000) -> np.ndarray:
    t = np.linspace(0, duration, int(duration * sr), endpoint=False)
    return (0.6 * np.sin(2 * np.pi * 170 * t)).astype(np.float32)


def wav_bytes(signal: np.ndarray, sr: int = 16000) -> bytes:
    import soundfile as sf

    buffer = io.BytesIO()
    sf.write(buffer, signal, sr, format="WAV", subtype="PCM_16")
    return buffer.getvalue()


@unittest.skipUnless(ML_DEPS_AVAILABLE, "torch/librosa/soundfile are not installed")
class PipelineTests(unittest.TestCase):
    def test_preprocess_audio_returns_normalized_speech(self):
        from ml.preprocess import preprocess_audio

        raw = wav_bytes(make_tone())
        cleaned, sr = preprocess_audio(raw)
        self.assertEqual(sr, 16000)
        self.assertEqual(cleaned.dtype, np.float32)
        self.assertEqual(cleaned.ndim, 1)
        self.assertGreater(len(cleaned) / sr, 0.5)
        self.assertAlmostEqual(float(np.max(np.abs(cleaned))), 0.95, places=5)

    def test_extract_mfcc_shapes(self):
        from ml.features import extract_mfcc

        signal = make_tone()
        self.assertEqual(extract_mfcc(signal, include_deltas=False).shape[0], 40)
        self.assertEqual(extract_mfcc(signal, include_deltas=True).shape[0], 120)

    def test_cnn_forward_produces_unit_norm_128d_embeddings(self):
        import torch

        from ml.model import VoiceEmbeddingCNN

        model = VoiceEmbeddingCNN().eval()
        x = torch.randn(2, 3, 40, 80)
        with torch.no_grad():
            embeddings = model(x)
        self.assertEqual(tuple(embeddings.shape), (2, 128))
        np.testing.assert_allclose(torch.norm(embeddings, dim=1).numpy(), 1.0, rtol=1e-5)

    def test_extract_embedding_cnn_variants(self):
        from ml.model import extract_embedding_cnn

        signal = make_tone()
        pure = extract_embedding_cnn(signal)
        legacy = extract_embedding_cnn(signal, variant="stats")
        self.assertEqual(pure.shape, (128,))
        self.assertEqual(legacy.shape, (128,))
        np.testing.assert_allclose(np.linalg.norm(pure), 1.0, rtol=1e-5)

    def test_cosine_similarity_and_dimension_guard(self):
        from ml.model import compute_similarity

        embedding = np.arange(8, dtype=np.float32)
        self.assertAlmostEqual(compute_similarity(embedding, embedding), 1.0, places=5)
        with self.assertRaises(ValueError):
            compute_similarity(embedding, embedding[:4])

    def test_embedding_serialization_roundtrip(self):
        from ml.model import bytes_to_embedding, embedding_to_bytes

        embedding = np.linspace(-1, 1, 128, dtype=np.float32)
        restored = bytes_to_embedding(embedding_to_bytes(embedding))
        np.testing.assert_array_equal(restored, embedding)

    def test_train_feature_loader_shape(self):
        from ml.train import load_feature_from_wav

        path = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as handle:
                path = handle.name
            with open(path, "wb") as handle:
                handle.write(wav_bytes(make_tone()))
            features = load_feature_from_wav(path)
            self.assertEqual(features.shape, (3, 40, 80))
            self.assertEqual(features.dtype, np.float32)
        finally:
            if path and os.path.exists(path):
                os.unlink(path)


if __name__ == "__main__":
    unittest.main()

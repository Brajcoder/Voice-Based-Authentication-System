"""Unit tests for dependency-free audio helpers (deliverables 8–9)."""

import unittest

import numpy as np

from ml.audio_utils import (
    apply_segments,
    clipping_ratio,
    energy_vad_mask,
    frame_signal,
    mask_to_segments,
    pad_or_truncate_frames,
    segment_speech,
)


SR = 16000


def synthetic_speech(duration: float = 1.5) -> np.ndarray:
    """Sine bursts separated by low-level noise (a predictable VAD target)."""
    t = np.linspace(0, duration, int(duration * SR), endpoint=False)
    signal = 0.005 * np.random.default_rng(0).standard_normal(t.size).astype(np.float32)
    for start, end in ((0.1, 0.6), (0.9, 1.4)):
        lo, hi = int(start * SR), int(end * SR)
        signal[lo:hi] = 0.8 * np.sin(2 * np.pi * 160 * t[lo:hi])
    return signal.astype(np.float32)


class AudioUtilsTests(unittest.TestCase):
    def test_frame_signal_shape_and_padding(self):
        samples = np.arange(95, dtype=np.float32)
        frames = frame_signal(samples, frame_size=40, hop_size=20)
        self.assertEqual(frames.shape, (4, 40))
        np.testing.assert_array_equal(frames[0], np.arange(40))
        np.testing.assert_array_equal(frames[-1, -5:], np.zeros(5))

    def test_energy_vad_detects_speech_frames(self):
        signal = synthetic_speech()
        mask = energy_vad_mask(signal, sr=SR)
        self.assertEqual(mask.size, 1 + (signal.size - 320) // 160)
        self.assertGreater(int(mask.sum()), 40)  # roughly 1 s of voiced frames
        self.assertLess(int(mask.sum()), mask.size)

    def test_segment_speech_removes_silent_regions(self):
        signal = synthetic_speech()
        # Use the energy detector explicitly: WebRTC VAD can classify low-level
        # synthetic noise as speech, which would make this fixture unsuitable.
        cleaned, segments = segment_speech(signal, sr=SR, method="energy")
        self.assertGreater(len(segments), 0)
        self.assertLess(cleaned.size, signal.size)
        self.assertGreater(cleaned.size, int(0.5 * SR))
        self.assertEqual(cleaned.dtype, np.float32)

    def test_mask_to_segments_and_apply_segments(self):
        signal = np.arange(1000, dtype=np.float32)
        mask = np.array([True, True, False, False, True, True])
        segments = mask_to_segments(
            mask,
            signal.size,
            sr=1000,
            frame_ms=20,
            hop_ms=20,
            pad_ms=0,
            min_segment_ms=20,
        )
        self.assertEqual(len(segments), 2)
        rebuilt = apply_segments(signal, segments)
        self.assertGreater(rebuilt.size, 0)
        self.assertEqual(rebuilt.dtype, np.float32)

    def test_pad_or_truncate_frames(self):
        features = np.arange(3 * 4 * 10, dtype=np.float32).reshape(3, 4, 10)
        padded = pad_or_truncate_frames(features, target_frames=12, axis=-1)
        self.assertEqual(padded.shape, (3, 4, 12))
        np.testing.assert_array_equal(padded[:, :, :10], features)

        truncated = pad_or_truncate_frames(features, target_frames=6, axis=-1)
        self.assertEqual(truncated.shape, (3, 4, 6))
        np.testing.assert_array_equal(truncated, features[:, :, 2:8])

    def test_clipping_ratio(self):
        signal = np.array([0.0, 0.5, 0.995, -1.0], dtype=np.float32)
        self.assertAlmostEqual(clipping_ratio(signal), 0.5)

    def test_ensure_1d_rejects_invalid_input(self):
        with self.assertRaises(ValueError):
            frame_signal(np.array([np.nan, 1.0], dtype=np.float32), 2, 1)


if __name__ == "__main__":
    unittest.main()

"""
Unit and benchmark tests for offline speaker verification.
Tests match, mismatch, missing profile, corrupted profile, disabled mode, fail-closed, and latency.
Sprint 4AA.1 Regression Protection suite.
"""

import time
import tempfile
import unittest
from pathlib import Path
import numpy as np

from src.core.config import ConfigManager
from src.speech.speaker_verification import SpeakerVerifier


class TestSpeakerVerification(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.profile_path = Path(self.temp_dir.name) / "speaker_profile.npz"

        self.config = ConfigManager()
        self.config.reset_to_defaults()
        self.config.set("speech.voice_identity.enabled", True)
        self.config.set("speech.voice_identity.threshold", 0.82)
        self.config.set("speech.voice_identity.profile_path", str(self.profile_path))

        # Generate synthetic speaker utterances using sine waves and harmonics
        sr = 16000
        t = np.linspace(0, 1.5, int(1.5 * sr), endpoint=False, dtype=np.float32)
        # Speaker A: F0 ~ 180 Hz with harmonics
        self.audio_speaker_a1 = 0.4 * np.sin(2 * np.pi * 180 * t) + 0.2 * np.sin(2 * np.pi * 360 * t) + 0.1 * np.sin(2 * np.pi * 540 * t)
        self.audio_speaker_a2 = 0.35 * np.sin(2 * np.pi * 182 * t) + 0.18 * np.sin(2 * np.pi * 364 * t) + 0.08 * np.sin(2 * np.pi * 546 * t)

        # Speaker B: F0 ~ 85 Hz with different harmonics (distinct male-like pitch)
        self.audio_speaker_b = 0.4 * np.sin(2 * np.pi * 85 * t) + 0.25 * np.sin(2 * np.pi * 170 * t) + 0.15 * np.sin(2 * np.pi * 255 * t)

        self.verifier = SpeakerVerifier(config=self.config)

    def tearDown(self):
        self.temp_dir.cleanup()

    # -------------------------------------------------------------------------
    # Baseline checks
    # -------------------------------------------------------------------------

    def test_disabled_feature_bypasses(self):
        """When disabled, verify always returns (True, 1.0, 'DISABLED')."""
        self.config.set("speech.voice_identity.enabled", False)
        is_match, score, reason = self.verifier.verify(self.audio_speaker_a1)
        self.assertTrue(is_match)
        self.assertEqual(score, 1.0)
        self.assertEqual(reason, "DISABLED")

    # -------------------------------------------------------------------------
    # Sprint 4AA.1 Required Test Cases (1-11)
    # -------------------------------------------------------------------------

    def test_1_valid_profile_loads(self):
        """1. Valid profile loads properly and is active."""
        success = self.verifier.enroll([self.audio_speaker_a1], sample_rate=16000, output_path=str(self.profile_path))
        self.assertTrue(success)
        self.assertTrue(self.profile_path.exists())

        loaded = self.verifier.load_profile(str(self.profile_path))
        self.assertTrue(loaded)
        self.assertIsNotNone(self.verifier.profile_centroid)
        self.assertEqual(self.verifier.profile_centroid.shape, (68,))
        self.assertAlmostEqual(float(np.linalg.norm(self.verifier.profile_centroid)), 1.0, places=5)

    def test_2_missing_profile_fails_closed(self):
        """2. When enabled but profile is missing, verification MUST fail closed."""
        self.assertFalse(self.profile_path.exists())
        is_match, score, reason = self.verifier.verify(self.audio_speaker_a1)
        self.assertFalse(is_match)
        self.assertEqual(score, 0.0)
        self.assertEqual(reason, "PROFILE_MISSING")

    def test_3_corrupt_profile_fails_closed(self):
        """3. When profile file contains junk bytes, verification MUST fail closed."""
        with open(self.profile_path, "wb") as f:
            f.write(b"NOT_A_VALID_NPZ_FILE_CORRUPT_BYTES_XYZ_123456789")

        verifier = SpeakerVerifier(config=self.config)
        is_match, score, reason = verifier.verify(self.audio_speaker_a1)
        self.assertFalse(is_match)
        self.assertEqual(score, 0.0)
        self.assertEqual(reason, "PROFILE_MISSING")

    def test_4_nan_profile_fails_safely(self):
        """4. Profile containing NaN in centroid fails closed safely."""
        nan_centroid = np.ones(68, dtype=np.float32)
        nan_centroid[10] = np.nan
        np.savez_compressed(str(self.profile_path), centroid=nan_centroid, num_utterances=1)

        loaded = self.verifier.load_profile(str(self.profile_path))
        self.assertFalse(loaded)
        self.assertIsNone(self.verifier.profile_centroid)

        is_match, score, reason = self.verifier.verify(self.audio_speaker_a1)
        self.assertFalse(is_match)
        self.assertEqual(reason, "PROFILE_MISSING")

    def test_5_inf_profile_fails_safely(self):
        """5. Profile containing Inf in centroid fails closed safely."""
        inf_centroid = np.ones(68, dtype=np.float32)
        inf_centroid[5] = np.inf
        np.savez_compressed(str(self.profile_path), centroid=inf_centroid, num_utterances=1)

        loaded = self.verifier.load_profile(str(self.profile_path))
        self.assertFalse(loaded)
        self.assertIsNone(self.verifier.profile_centroid)

        is_match, score, reason = self.verifier.verify(self.audio_speaker_a1)
        self.assertFalse(is_match)
        self.assertEqual(reason, "PROFILE_MISSING")

    def test_6_dimension_mismatch_fails_safely(self):
        """6. Profile with wrong dimensions (e.g. 32 instead of 68) fails safely."""
        wrong_centroid = np.ones(32, dtype=np.float32) / np.sqrt(32)
        np.savez_compressed(str(self.profile_path), centroid=wrong_centroid, num_utterances=1)

        loaded = self.verifier.load_profile(str(self.profile_path))
        self.assertFalse(loaded)
        self.assertIsNone(self.verifier.profile_centroid)

        is_match, score, reason = self.verifier.verify(self.audio_speaker_a1)
        self.assertFalse(is_match)
        self.assertEqual(reason, "PROFILE_MISSING")

    def test_7_self_verification_works(self):
        """7. Self-verification of enrolled voice succeeds with high score."""
        self.verifier.enroll([self.audio_speaker_a1], sample_rate=16000, output_path=str(self.profile_path))
        is_match, score, reason = self.verifier.verify(self.audio_speaker_a1)
        self.assertTrue(is_match)
        self.assertEqual(reason, "MATCH")
        self.assertGreaterEqual(score, self.verifier.threshold)

    def test_8_enrollment_rejects_quiet_sample(self):
        """8. Enrollment rejects near-silent or completely quiet samples."""
        quiet_sample = np.zeros(16000 * 2, dtype=np.float32) # pure silence
        success = self.verifier.enroll([quiet_sample], sample_rate=16000, output_path=str(self.profile_path))
        self.assertFalse(success)
        self.assertFalse(self.profile_path.exists())

    def test_9_enrollment_rejects_invalid_sample(self):
        """9. Enrollment rejects samples that fail acoustic feature extraction."""
        invalid_sample = np.array([np.nan] * 5000, dtype=np.float32)
        success = self.verifier.enroll([invalid_sample], sample_rate=16000, output_path=str(self.profile_path))
        self.assertFalse(success)
        self.assertFalse(self.profile_path.exists())

    def test_10_profile_sample_count_remains_correct(self):
        """10. Profile sample count accurately reflects accepted utterances."""
        valid_u1 = self.audio_speaker_a1
        valid_u2 = self.audio_speaker_a2
        quiet_u = np.zeros(16000, dtype=np.float32) # Should be rejected

        success = self.verifier.enroll(
            [valid_u1, quiet_u, valid_u2],
            sample_rate=16000,
            output_path=str(self.profile_path)
        )
        self.assertTrue(success)
        self.assertEqual(self.verifier.profile_meta["num_utterances"], 2)

        # Re-load directly from disk to verify serialization
        with np.load(str(self.profile_path), allow_pickle=False) as data:
            self.assertEqual(int(data["num_utterances"]), 2)
            if "enrolled_vectors" in data:
                self.assertEqual(data["enrolled_vectors"].shape[0], 2)

    def test_11_runtime_and_enrollment_feature_dimensions_match(self):
        """11. Runtime verify features and enrollment features have identical 68-d dimension."""
        feat_runtime = self.verifier.extract_features(self.audio_speaker_a1, sr=16000)
        feat_enroll = self.verifier.extract_features(self.audio_speaker_a2, sr=16000)
        self.assertEqual(feat_runtime.shape, (68,))
        self.assertEqual(feat_enroll.shape, (68,))
        self.assertEqual(feat_runtime.shape, feat_enroll.shape)

    # -------------------------------------------------------------------------
    # Verification behavior tests
    # -------------------------------------------------------------------------

    def test_enroll_and_match(self):
        """Enrolling speaker A and testing with second speaker A utterance should MATCH."""
        self.verifier.enroll([self.audio_speaker_a1], sample_rate=16000, output_path=str(self.profile_path))
        is_match, score, reason = self.verifier.verify(self.audio_speaker_a2)
        self.assertTrue(is_match, f"Expected match, got score {score}")
        self.assertEqual(reason, "MATCH")
        self.assertGreaterEqual(score, self.verifier.threshold)

    def test_enroll_and_mismatch(self):
        """Enrolled speaker A tested against speaker B must MISMATCH."""
        self.verifier.enroll([self.audio_speaker_a1], sample_rate=16000, output_path=str(self.profile_path))
        is_match, score, reason = self.verifier.verify(self.audio_speaker_b)
        self.assertFalse(is_match, f"Expected mismatch, got score {score}")
        self.assertEqual(reason, "MISMATCH")
        self.assertLess(score, self.verifier.threshold)

    def test_audio_too_short_rejected(self):
        """Short micro-transient (<200ms) is rejected."""
        self.verifier.enroll([self.audio_speaker_a1], sample_rate=16000, output_path=str(self.profile_path))
        short_audio = np.ones(500, dtype=np.float32) * 0.1
        is_match, score, reason = self.verifier.verify(short_audio)
        self.assertFalse(is_match)
        self.assertEqual(reason, "AUDIO_TOO_SHORT")

    def test_verification_latency_benchmark(self):
        """Verify feature extraction and verification executes in under 25ms."""
        self.verifier.enroll([self.audio_speaker_a1], sample_rate=16000, output_path=str(self.profile_path))

        # Warmup
        self.verifier.verify(self.audio_speaker_a2)

        latencies = []
        for _ in range(20):
            t0 = time.perf_counter()
            self.verifier.verify(self.audio_speaker_a2)
            latencies.append((time.perf_counter() - t0) * 1000.0)

        p50 = float(np.percentile(latencies, 50))
        p95 = float(np.percentile(latencies, 95))
        logger = __import__("logging").getLogger("test")
        logger.info(f"Speaker Verification Benchmark: p50={p50:.2f}ms, p95={p95:.2f}ms")
        self.assertLess(p50, 25.0, f"p50 latency {p50:.2f}ms exceeded 25ms budget!")


if __name__ == "__main__":
    unittest.main()

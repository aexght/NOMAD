"""
Speaker Verification Module

Responsibility: Offline, lightweight acoustic speaker verification.
Ensures wake phrases and barge-in actions originate from the enrolled user.
Uses spectral, cepstral (MFCC), and pitch acoustic statistics with zero external models.
"""

import os
import time
import logging
from pathlib import Path
from typing import Optional, Tuple, List
import numpy as np
import scipy.fft

logger = logging.getLogger("nomad.SpeakerVerification")

class SpeakerVerifier:
    """
    Offline acoustic speaker verifier using statistical cepstral & pitch profiling.
    Fail-closed: if enabled and profile is missing or corrupted, access is denied.
    """

    def __init__(self, config = None):
        self.config = config
        self.profile_centroid: Optional[np.ndarray] = None
        self.profile_meta: dict = {}
        self._loaded_path: Optional[str] = None
        
        # Load profile if path exists
        self.reload_profile()

    @property
    def is_enabled(self) -> bool:
        if self.config:
            return bool(self.config.get("speech.voice_identity.enabled", False))
        return False

    @property
    def threshold(self) -> float:
        if self.config:
            return float(self.config.get("speech.voice_identity.threshold", 0.82))
        return 0.82

    @property
    def profile_path(self) -> str:
        if self.config:
            return str(self.config.get("speech.voice_identity.profile_path", "memory_data/identity/speaker_profile.npz"))
        return "memory_data/identity/speaker_profile.npz"

    def reload_profile(self) -> bool:
        """Attempt to load the speaker profile from the configured path."""
        target_path = self.profile_path
        return self.load_profile(target_path)

    def load_profile(self, path: str) -> bool:
        """
        Loads enrolled speaker centroid from .npz file.
        Returns True if successfully loaded, False otherwise.
        Fail-closed: returns False if missing, unreadable, NaN/Inf, or shape mismatch.
        """
        p = Path(path)
        if not p.is_file():
            self.profile_centroid = None
            self._loaded_path = None
            return False

        try:
            with np.load(str(p), allow_pickle=False) as data:
                if "centroid" not in data:
                    logger.error(f"Speaker profile at {path} is missing 'centroid' key.")
                    self.profile_centroid = None
                    return False
                centroid = data["centroid"].astype(np.float32)
                if centroid.shape != (68,):
                    logger.error(f"Speaker profile at {path} has invalid shape {centroid.shape}, expected (68,).")
                    self.profile_centroid = None
                    return False
                if np.isnan(centroid).any() or np.isinf(centroid).any():
                    logger.error(f"Speaker profile at {path} contains NaN or Inf values.")
                    self.profile_centroid = None
                    return False
                norm = np.linalg.norm(centroid)
                if norm == 0 or np.isnan(norm) or np.isinf(norm):
                    logger.error(f"Speaker profile at {path} has invalid zero/nan/inf centroid.")
                    self.profile_centroid = None
                    return False
                self.profile_centroid = centroid / norm
                self.profile_meta = {
                    "num_utterances": int(data.get("num_utterances", 0)),
                    "created_at": float(data.get("created_at", 0.0)),
                    "version": str(data.get("version", "1.0"))
                }
                if "enrolled_vectors" in data:
                    self.profile_meta["enrolled_vectors"] = data["enrolled_vectors"].astype(np.float32)
                self._loaded_path = str(p)
                logger.info(
                    f"Loaded speaker profile from {path} "
                    f"(profile_samples_loaded={self.profile_meta['num_utterances']})."
                )
                return True
        except Exception as e:
            logger.error(f"Corrupted speaker profile at {path}: {e}")
            self.profile_centroid = None
            self._loaded_path = None
            return False

    @staticmethod
    def _estimate_pitch_stats(audio: np.ndarray, sr: int = 16000, frame_len: int = 512, hop_len: int = 160) -> Tuple[float, float]:
        """Estimate fundamental frequency (F0) median and standard deviation."""
        min_lag = int(sr / 400) # max 400 Hz
        max_lag = int(sr / 70)  # min 70 Hz
        pitches = []
        for i in range(0, len(audio) - frame_len, hop_len):
            frame = audio[i:i+frame_len]
            energy = np.sum(frame**2)
            if energy < 0.001:
                continue
            corr = np.correlate(frame, frame, mode='full')
            corr = corr[len(frame)-1:]
            if len(corr) > max_lag:
                peak_lag = min_lag + np.argmax(corr[min_lag:max_lag])
                peak_val = corr[peak_lag]
                if peak_val > 0.35 * corr[0]:
                    pitch_hz = sr / peak_lag
                    pitches.append(pitch_hz)
        if len(pitches) == 0:
            return 0.0, 0.0
        return float(np.median(pitches)), float(np.std(pitches))

    @classmethod
    def extract_features(cls, audio: np.ndarray, sr: int = 16000) -> np.ndarray:
        """
        Extract normalized acoustic biometric vector (MFCC stats + deltas + pitch + spectral envelope).
        Output is a fixed-dimension L2-normalized vector.
        Canonical sample rate is 16000 Hz. Audio at other sample rates will be resampled.
        """
        total_dim = 68 # 16*4 + 4
        if audio is None or len(audio) == 0:
            return np.zeros(total_dim, dtype=np.float32)

        # Enforce canonical 16kHz
        if sr != 16000 and len(audio) > 1:
            n_samples = int(len(audio) * 16000 / sr)
            audio = np.interp(
                np.linspace(0, len(audio) - 1, n_samples),
                np.arange(len(audio)),
                audio
            ).astype(np.float32)
            sr = 16000

        n_mfcc = 16
        n_fft = 512
        hop_length = 160

        if len(audio) < n_fft:
            return np.zeros(total_dim, dtype=np.float32)

        # Pre-emphasis
        emphasized = np.append(audio[0], audio[1:] - 0.97 * audio[:-1]).astype(np.float32)
        num_frames = 1 + int((len(emphasized) - n_fft) / hop_length)
        if num_frames <= 0:
            return np.zeros(total_dim, dtype=np.float32)

        frames = np.lib.stride_tricks.as_strided(
            emphasized,
            shape=(num_frames, n_fft),
            strides=(emphasized.strides[0] * hop_length, emphasized.strides[0])
        )

        # VAD filtering: isolate frames with energy > 5% of peak frame energy
        frame_energy = np.sum(frames**2, axis=1)
        peak_e = np.max(frame_energy)
        if peak_e > 0:
            active = frame_energy > (0.05 * peak_e)
            if np.sum(active) >= 4:
                frames = frames[active]
                num_frames = len(frames)

        windowed = frames * np.hamming(n_fft)
        mag = np.abs(np.fft.rfft(windowed, n=n_fft))
        pow_spec = (1.0 / n_fft) * (mag ** 2)

        # Spectral centroid
        freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
        mag_sums = np.maximum(np.sum(mag, axis=1), 1e-10)
        sc = np.sum(mag * freqs, axis=1) / mag_sums
        sc_mean = float(np.mean(sc))
        sc_std = float(np.std(sc))

        # Mel filterbank
        n_mels = 32
        low_mel = 0.0
        high_mel = float(2595.0 * np.log10(1.0 + (sr / 2.0) / 700.0))
        mel_points = np.linspace(low_mel, high_mel, n_mels + 2)
        hz_points = 700.0 * (10.0**(mel_points / 2595.0) - 1.0)
        bins = np.floor((n_fft + 1) * hz_points / sr).astype(int)

        fbank = np.zeros((n_mels, int(np.floor(n_fft / 2 + 1))), dtype=np.float32)
        for m in range(1, n_mels + 1):
            for k in range(bins[m - 1], bins[m]):
                fbank[m - 1, k] = (k - bins[m - 1]) / max(1, (bins[m] - bins[m - 1]))
            for k in range(bins[m], bins[m + 1]):
                fbank[m - 1, k] = (bins[m + 1] - k) / max(1, (bins[m + 1] - bins[m]))

        fb = np.dot(pow_spec, fbank.T)
        fb = 20.0 * np.log10(np.maximum(fb, 1e-10))
        mfcc = scipy.fft.dct(fb, type=2, axis=-1, norm='ortho')[:, 1:n_mfcc+1] # drop c0

        # Feature statistics
        mfcc_mean = np.mean(mfcc, axis=0)
        mfcc_std = np.std(mfcc, axis=0)
        delta = np.gradient(mfcc, axis=0) if len(mfcc) > 1 else np.zeros_like(mfcc)
        d_mean = np.mean(delta, axis=0)
        d_std = np.std(delta, axis=0)

        # Pitch statistics
        f0_med, f0_std = cls._estimate_pitch_stats(audio, sr)

        vec = np.concatenate([
            mfcc_mean,
            mfcc_std,
            d_mean,
            d_std,
            np.array([f0_med / 300.0, f0_std / 100.0, sc_mean / 4000.0, sc_std / 2000.0], dtype=np.float32)
        ]).astype(np.float32)

        if np.isnan(vec).any() or np.isinf(vec).any():
            return np.zeros(total_dim, dtype=np.float32)

        norm = np.linalg.norm(vec)
        if norm > 0 and not np.isnan(norm) and not np.isinf(norm):
            return vec / norm
        return np.zeros(total_dim, dtype=np.float32)

    def verify(self, audio_data: np.ndarray, sample_rate: int = 16000) -> Tuple[bool, float, str]:
        """
        Verify if the given audio matches the enrolled speaker.
        Returns: (is_match, similarity_score, reason)
        """
        if not self.is_enabled:
            return True, 1.0, "DISABLED"

        # Fail-closed checks
        if self.profile_centroid is None:
            # Try reloading in case profile was just saved
            if not self.reload_profile():
                logger.warning("Speaker verification REJECTED: profile missing or unreadable (fail-closed).")
                return False, 0.0, "PROFILE_MISSING"

        if audio_data is None or len(audio_data) < int(sample_rate * 0.2): # Min 200ms
            logger.info("Speaker verification REJECTED: audio segment too short.")
            return False, 0.0, "AUDIO_TOO_SHORT"

        t0 = time.perf_counter()
        feat = self.extract_features(audio_data, sr=sample_rate)
        if np.linalg.norm(feat) == 0 or np.isnan(feat).any() or np.isinf(feat).any():
            return False, 0.0, "SILENT_OR_INVALID"

        score = float(np.dot(feat, self.profile_centroid))
        latency_ms = (time.perf_counter() - t0) * 1000.0

        is_match = score >= self.threshold
        reason = "MATCH" if is_match else "MISMATCH"

        logger.info(
            f"Speaker Verification: {reason} (score={score:.4f}, "
            f"threshold={self.threshold:.4f}, latency={latency_ms:.2f}ms)"
        )
        return is_match, score, reason

    def enroll(
        self,
        utterances: List[np.ndarray],
        sample_rate: int = 16000,
        output_path: Optional[str] = None
    ) -> bool:
        """
        Enroll a user from multiple audio utterances.
        Computes the canonical centroid, saves to output_path.
        Deletes any temporary resources.
        """
        enrollment_samples_recorded = len(utterances) if utterances else 0
        enrollment_samples_accepted = 0
        enrollment_samples_rejected = 0

        if not utterances:
            logger.error("Enrollment failed: no utterances provided.")
            logger.info(
                f"Speaker enrollment diagnostics: enrollment_samples_recorded={enrollment_samples_recorded}, "
                f"enrollment_samples_accepted={enrollment_samples_accepted}, enrollment_samples_rejected={enrollment_samples_rejected}"
            )
            return False

        vectors = []
        for i, u in enumerate(utterances):
            if u is None or len(u) < int(sample_rate * 0.2):
                logger.warning(f"Enrollment utterance {i} too short (<200ms), rejecting.")
                enrollment_samples_rejected += 1
                continue

            peak = float(np.max(np.abs(u))) if len(u) > 0 else 0.0
            if peak < 0.005:
                logger.warning(f"Enrollment utterance {i} too quiet (peak={peak:.6f}), rejecting.")
                enrollment_samples_rejected += 1
                continue

            v = self.extract_features(u, sr=sample_rate)
            v_norm = np.linalg.norm(v)
            if v_norm == 0 or np.isnan(v_norm) or np.isinf(v_norm):
                logger.warning(f"Enrollment utterance {i} failed feature extraction (invalid norm), rejecting.")
                enrollment_samples_rejected += 1
                continue

            vectors.append(v)
            enrollment_samples_accepted += 1

        logger.info(
            f"Speaker enrollment diagnostics: enrollment_samples_recorded={enrollment_samples_recorded}, "
            f"enrollment_samples_accepted={enrollment_samples_accepted}, enrollment_samples_rejected={enrollment_samples_rejected}"
        )

        if len(vectors) < 1:
            logger.error("Enrollment failed: insufficient valid utterances.")
            return False

        # Compute centroid
        centroid = np.mean(vectors, axis=0)
        norm = np.linalg.norm(centroid)
        if norm == 0 or np.isnan(norm) or np.isinf(norm):
            logger.error("Enrollment failed: invalid centroid computed.")
            return False
        centroid = centroid / norm

        target_path = Path(output_path or self.profile_path)
        target_path.parent.mkdir(parents=True, exist_ok=True)

        try:
            profile_samples_saved = len(vectors)
            np.savez_compressed(
                str(target_path),
                centroid=centroid.astype(np.float32),
                enrolled_vectors=np.array(vectors, dtype=np.float32),
                num_utterances=profile_samples_saved,
                created_at=time.time(),
                version="1.0"
            )
            self.load_profile(str(target_path))
            logger.info(
                f"Speaker enrolled successfully at {target_path} "
                f"(profile_samples_saved={profile_samples_saved})."
            )
            return True
        except Exception as e:
            logger.error(f"Failed to save speaker profile: {e}")
            return False

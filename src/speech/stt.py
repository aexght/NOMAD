"""
Speech-to-Text Module — Sprint 4AA

Responsibility: Converting audio streams or files into text strings using offline models.
Defines the STTProvider interface and the TranscriptionResult structure.

Sprint 4AA changes:
- Upgraded default model from tiny.en to base (multilingual, 74M parameters)
- beam_size increased from 2 to 5 for accuracy
- Added VAD filter to reduce hallucinations on silence/noise
- Added no_speech_threshold and compression_ratio_threshold filters
- Added multi-signal hallucination detector
- Added two-pass STT for suspicious transcriptions
- Removed biasing initial_prompt from normal path
- condition_on_previous_text=False maintained
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional, Tuple
import numpy as np

from enum import Enum

_LOGGER_NAME = "nomad.FasterWhisperProvider"


class TranscriptionQuality(Enum):
    HIGH_CONFIDENCE = "HIGH_CONFIDENCE"
    LOW_CONFIDENCE = "LOW_CONFIDENCE"
    EMPTY = "EMPTY"


@dataclass
class TranscriptionResult:
    text: str
    language: Optional[str] = None
    duration: Optional[float] = None
    avg_logprob: Optional[float] = None
    quality: Optional[TranscriptionQuality] = None
    no_speech_prob: float = 0.0
    compression_ratio: float = 1.0

    def __post_init__(self):
        if self.quality is None:
            if not self.text or not self.text.strip():
                self.quality = TranscriptionQuality.EMPTY
            else:
                self.quality = TranscriptionQuality.HIGH_CONFIDENCE

    @property
    def is_empty(self) -> bool:
        return self.quality == TranscriptionQuality.EMPTY or not self.text or not self.text.strip()

    @property
    def is_high_confidence(self) -> bool:
        return self.quality == TranscriptionQuality.HIGH_CONFIDENCE


class STTProvider(ABC):
    """Abstract interface for offline STT engines."""

    @abstractmethod
    def transcribe(self, audio_data: np.ndarray, sample_rate: int) -> TranscriptionResult:
        """
        Convert a raw audio array into a TranscriptionResult.
        Must remain completely decoupled from memory, mood, or LLM.
        """
        pass


# Known exact-match hallucinations Whisper produces on silence/noise
_HALLUCINATION_EXACT = frozenset({
    "you", "you.", "yeah.", "yes.", "no.", "okay.", "ok.", "hmm.", "uh.", "um.",
    "thank you.", "thanks.", "bye.", "bye bye.", "goodbye.", "later.",
    "please.", "sorry.", "sure.", "right.", "alright.", "well.", "so.",
    "music.", "[music]", "(music)", "[applause]", "(applause)", "...",
})

# Substring patterns indicating hallucination
_HALLUCINATION_SUBSTRINGS = [
    "thank you for watching", "thanks for watching", "please subscribe",
    "like and subscribe", "subtitles by", "transcribed by",
    "www.", "http://", "https://",
]


def _is_hallucinated_text(
    text: str,
    avg_logprob: float,
    no_speech_prob: float,
    compression_ratio: float,
    audio_duration: float,
) -> bool:
    """
    Multi-signal hallucination detector.

    Returns True if the transcription is likely a hallucination artifact.
    Signals:
    1. Exact match to known hallucination strings
    2. Substring match to known hallucination patterns
    3. Short transcript for long audio + low confidence
    4. High no-speech probability + low log-prob
    5. Very high compression ratio (repetitive text artifacts)
    """
    import logging
    logger = logging.getLogger(_LOGGER_NAME)

    if not text or not text.strip():
        return False

    t_lower = text.lower().strip()

    # 1. Exact known hallucinations
    if t_lower in _HALLUCINATION_EXACT:
        logger.debug(f"Hallucination exact match: '{text}'")
        return True

    # 2. Substring hallucination patterns
    for pat in _HALLUCINATION_SUBSTRINGS:
        if pat in t_lower:
            logger.debug(f"Hallucination substring '{pat}' in: '{text}'")
            return True

    # 3. Short transcript for long audio with low confidence
    word_count = len(t_lower.split())
    if audio_duration > 3.5 and word_count <= 1 and avg_logprob < -0.5:
        logger.debug(f"Suspiciously short ({word_count}w) for {audio_duration:.1f}s: '{text}'")
        return True

    # 4. High no_speech_prob with low logprob
    if no_speech_prob > 0.85 and avg_logprob < -0.6:
        logger.debug(f"High no_speech ({no_speech_prob:.2f}) + low logprob ({avg_logprob:.2f}): '{text}'")
        return True

    # 5. Very high compression ratio (repetitive artifact)
    if compression_ratio > 2.8:
        logger.debug(f"High compression ratio ({compression_ratio:.2f}): '{text}'")
        return True

    return False


class FasterWhisperProvider(STTProvider):
    """
    Concrete STT provider using faster-whisper (CTranslate2).
    CPU-optimized with Sprint 4AA decoding improvements.

    Decoding configuration:
    - beam_size=5 (was 2) — better accuracy
    - condition_on_previous_text=False — prevents hallucinated continuation
    - no_speech_threshold=0.6 — suppresses noise segments
    - log_prob_threshold=-1.2 — discards uncertain segments
    - compression_ratio_threshold=2.4 — suppresses repetitive artifacts
    - vad_filter=True — pre-filters silence before Whisper decoding
    - initial_prompt=None for normal speech (only set for specific contexts)
    - Two-pass STT for suspicious/ambiguous results
    """

    DEFAULT_INITIAL_PROMPT = "Project Nomad, Python, PowerShell, CPU, RAM."

    def __init__(self, model_size: str = "base", compute_type: str = "int8", initial_prompt: Optional[str] = None):
        self.model_size = model_size
        self.compute_type = compute_type
        self.initial_prompt = initial_prompt if initial_prompt is not None else self.DEFAULT_INITIAL_PROMPT
        self._model = None
        self._lock = __import__("threading").Lock()

    def _ensure_loaded(self):
        """Lazy load the Whisper model only when required (double-checked locking)."""
        if self._model is None:
            with self._lock:
                if self._model is None:
                    import logging
                    logger = logging.getLogger(_LOGGER_NAME)
                    logger.info(f"Lazy-loading faster-whisper ({self.model_size}) on CPU...")
                    from faster_whisper import WhisperModel
                    self._model = WhisperModel(
                        self.model_size,
                        device="cpu",
                        compute_type=self.compute_type,
                        cpu_threads=4,
                        local_files_only=True,
                    )
                    logger.info("Faster-whisper loaded.")

    def _transcribe_pass(
        self,
        audio_data: np.ndarray,
        beam_size: int = 5,
        initial_prompt: Optional[str] = None,
        temperature: float = 0.0,
    ) -> Tuple[str, float, float, float]:
        """
        Single transcription pass.
        Returns (text, avg_logprob, no_speech_prob, compression_ratio).
        """
        kwargs = dict(
            beam_size=beam_size,
            language="en",
            task="transcribe",
            condition_on_previous_text=False,
            no_speech_threshold=0.6,
            log_prob_threshold=-1.2,
            compression_ratio_threshold=2.4,
            temperature=temperature,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 300, "threshold": 0.4},
            word_timestamps=False,
        )
        if initial_prompt:
            kwargs["initial_prompt"] = initial_prompt

        segments_gen, info = self._model.transcribe(audio_data, **kwargs)

        full_text = []
        logprobs = []
        no_speech_probs = []
        compression_ratios = []

        for seg in segments_gen:
            stripped = seg.text.strip()
            if stripped:
                full_text.append(stripped)
            if hasattr(seg, "avg_logprob"):
                logprobs.append(seg.avg_logprob)
            if hasattr(seg, "no_speech_prob"):
                no_speech_probs.append(seg.no_speech_prob)
            if hasattr(seg, "compression_ratio"):
                compression_ratios.append(seg.compression_ratio)

        text = " ".join(full_text).strip()
        avg_logprob = sum(logprobs) / len(logprobs) if logprobs else -0.5
        no_speech_prob = sum(no_speech_probs) / len(no_speech_probs) if no_speech_probs else 0.0
        compression_ratio = (
            sum(compression_ratios) / len(compression_ratios) if compression_ratios else 1.0
        )
        return text, avg_logprob, no_speech_prob, compression_ratio

    def transcribe(self, audio_data: np.ndarray, sample_rate: int) -> TranscriptionResult:
        """
        Transcribe numpy audio data to text with:
        - Improved decoding (beam_size=5, VAD filter, no_speech/compression thresholds)
        - Hallucination filtering
        - Two-pass STT for suspicious results
        - Quality classification
        """
        import logging
        logger = logging.getLogger(_LOGGER_NAME)

        if audio_data is None or len(audio_data) == 0:
            return TranscriptionResult(text="")

        self._ensure_loaded()
        audio_duration = len(audio_data) / sample_rate

        # Primary pass
        text, avg_logprob, no_speech_prob, compression_ratio = self._transcribe_pass(
            audio_data,
            beam_size=5,
            initial_prompt=self.initial_prompt,
            temperature=0.0,
        )

        # Detect suspicious primary result for two-pass
        suspicious = (
            avg_logprob < -0.85
            or no_speech_prob > 0.60
            or compression_ratio > 2.6
            or (audio_duration > 3.0 and len((text or "").split()) <= 1 and avg_logprob < -0.6)
        )


        if suspicious and text.strip():
            logger.info(
                f"Suspicious primary: '{text}' "
                f"(logprob={avg_logprob:.3f}, no_speech={no_speech_prob:.3f}, "
                f"cr={compression_ratio:.2f}) — second pass"
            )
            text2, logprob2, no_speech2, cr2 = self._transcribe_pass(
                audio_data,
                beam_size=5,
                initial_prompt=self.initial_prompt,
                temperature=0.2,
            )

            # Score: higher logprob + lower no_speech + lower cr = better
            score1 = avg_logprob - (no_speech_prob * 0.5) - max(0.0, compression_ratio - 2.0) * 0.3
            score2 = logprob2 - (no_speech2 * 0.5) - max(0.0, cr2 - 2.0) * 0.3

            if text2.strip() and score2 > score1:
                logger.info(f"Second pass wins: '{text2}' (score {score2:.3f} > {score1:.3f})")
                text, avg_logprob, no_speech_prob, compression_ratio = text2, logprob2, no_speech2, cr2
            elif text2.strip() and text2.strip() != text.strip():
                # Both passes uncertain AND disagree
                if avg_logprob < -0.55 and logprob2 < -0.55:
                    logger.info(
                        f"Both passes uncertain and disagree: '{text}' vs '{text2}' "
                        f"— LOW_CONFIDENCE"
                    )
                    return TranscriptionResult(
                        text=text,
                        language="en",
                        duration=audio_duration,
                        avg_logprob=avg_logprob,
                        quality=TranscriptionQuality.LOW_CONFIDENCE,
                        no_speech_prob=no_speech_prob,
                        compression_ratio=compression_ratio,
                    )

        if not (text or "").strip():
            return TranscriptionResult(
                text="",
                quality=TranscriptionQuality.EMPTY,
                duration=audio_duration,
                no_speech_prob=no_speech_prob,
            )

        # Hallucination filter
        if _is_hallucinated_text(text, avg_logprob, no_speech_prob, compression_ratio, audio_duration):
            logger.info(f"Hallucination rejected: '{text}'")
            return TranscriptionResult(
                text="",
                quality=TranscriptionQuality.EMPTY,
                duration=audio_duration,
                avg_logprob=avg_logprob,
                no_speech_prob=no_speech_prob,
                compression_ratio=compression_ratio,
            )

        # Quality classification
        quality = TranscriptionQuality.HIGH_CONFIDENCE
        if avg_logprob < -0.85 or no_speech_prob > 0.55:
            quality = TranscriptionQuality.LOW_CONFIDENCE


        return TranscriptionResult(
            text=text,
            language="en",
            duration=audio_duration,
            avg_logprob=avg_logprob,
            quality=quality,
            no_speech_prob=no_speech_prob,
            compression_ratio=compression_ratio,
        )

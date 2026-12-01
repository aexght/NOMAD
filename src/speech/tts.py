"""
Text-to-Speech Module

Responsibility: Converting text strings into synthesized audio output.
Defines the voice abstraction and mood-to-voice mapping.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
import logging
import random
from typing import Dict, Any, Optional, List, Tuple

from src.mood.emotional_state import Mood

logger = logging.getLogger("nomad.KokoroProvider")

@dataclass
class VoiceProfile:
    """Stable characteristics of WHO Nomad sounds like."""
    provider: str = "kokoro"
    voice_id: str = "af_nicole"
    language: str = "en-us"
    base_speed: float = 1.0
    base_pitch: float = 1.0
    base_energy: float = 1.0
    description: str = "baseline single-voice digital companion (af_nicole)"

    @classmethod
    def from_config(cls, config=None) -> "VoiceProfile":
        """Construct VoiceProfile using configured voice and base_speed with safe defaults."""
        if config is None:
            return cls()
        voice = config.get("speech.tts.voice", "af_nicole") or "af_nicole"
        base_speed = config.get("speech.tts.base_speed", 1.0)
        if base_speed is None:
            base_speed = 1.0
        return cls(voice_id=voice, base_speed=float(base_speed))

@dataclass
class VoiceState:
    """Temporary properties of HOW Nomad sounds RIGHT NOW."""
    speed: float = 1.0
    pitch: float = 1.0
    energy: float = 1.0
    intensity: float = 0.0
    emotional_delivery: str = "neutral"
    # Optional provider-specific override
    voice_override: str = ""
    sentence_pause: float = 0.25
    clause_pause: float = 0.10

class TTSProvider(ABC):
    """Abstract interface for offline TTS engines."""
    
    @abstractmethod
    def synthesize(self, text: str, state: VoiceState, profile: VoiceProfile) -> tuple[Any, int]:
        """
        Generate audio samples and sample rate from text using the given delivery state.
        """
        pass

class BenignPhonemizerWarningFilter(logging.Filter):
    """
    Narrowly filters the benign espeak-ng 'words count mismatch' warning emitted during
    phonemization post-processing, while strictly preserving all other phonemizer warnings and errors.
    """
    def filter(self, record: logging.LogRecord) -> bool:
        return "words count mismatch" not in record.getMessage()


class KokoroProvider(TTSProvider):
    """Concrete TTS provider using the Kokoro ONNX model with voice-blend support."""

    PREDEFINED_BLENDS: Dict[str, list[tuple[str, float]]] = {
        "nomad_default_female": [("af_nicole", 1.00)],
    }

    DEFAULT_SEARCH_FILLERS: list[str] = [
        "One sec...",
        "Let me check...",
        "Hold on, checking...",
    ]
    
    def __init__(self, model_path: str = "models/tts/kokoro-v0_19.onnx", voices_path: str = "models/tts/voices.bin"):
        from pathlib import Path
        project_root = Path(__file__).resolve().parent.parent.parent
        p_model = Path(model_path)
        p_voices = Path(voices_path)
        self._model_path = str(p_model if p_model.is_absolute() else (project_root / p_model).resolve())
        self._voices_path = str(p_voices if p_voices.is_absolute() else (project_root / p_voices).resolve())
        self._kokoro = None
        self._blend_cache: Dict[str, Any] = {}
        self._filler_clips: list[tuple[Any, int]] = []
        self._last_filler_idx: int = -1
        self._lock = __import__('threading').Lock()
        
    def _ensure_loaded(self):
        """Lazy load the model only when required."""
        if self._kokoro is None:
            with self._lock:
                if self._kokoro is None:
                    import logging
                    phonemizer_logger = logging.getLogger("phonemizer")
                    phonemizer_logger.addFilter(BenignPhonemizerWarningFilter())
                    for h in phonemizer_logger.handlers:
                        h.addFilter(BenignPhonemizerWarningFilter())
                    logger = logging.getLogger("nomad.KokoroProvider")
                    logger.info("Lazy-loading Kokoro TTS model...")
                    from kokoro_onnx import Kokoro
                    self._kokoro = Kokoro(self._model_path, self._voices_path)
                    logger.info("Kokoro loaded.")

    def get_voice_tensor(self, voice_id: Any) -> Any:
        """
        Resolve a voice identifier (built-in name or blend ID) into an ONNX-ready
        voice style tensor (or string if built-in string).
        Caches computed blend vectors in memory.
        """
        import numpy as np

        if isinstance(voice_id, np.ndarray):
            return voice_id.astype(np.float32)

        if not isinstance(voice_id, str):
            voice_id = str(voice_id)

        self._ensure_loaded()
        if voice_id in self._blend_cache:
            return self._blend_cache[voice_id]

        if voice_id in self.PREDEFINED_BLENDS:
            components = self.PREDEFINED_BLENDS[voice_id]
            blended = None
            for name, weight in components:
                style = self._kokoro.get_voice_style(name)
                weighted = weight * style
                blended = weighted if blended is None else blended + weighted
            blended = blended.astype(np.float32)
            self._blend_cache[voice_id] = blended
            return blended

        # Built-in or directly named voice (e.g. "af_sarah", "af_nicole")
        return voice_id
                    
    def synthesize(self, text: str, state: VoiceState, profile: VoiceProfile) -> tuple[Any, int]:
        """Synthesize text and return (numpy_array, sample_rate)."""
        self._ensure_loaded()
        
        # Normalize text to strip visual markdown (e.g. asterisks) while preserving spoken content
        from src.speech.tts_normalizer import normalize_for_speech
        clean_text = normalize_for_speech(text)
        if not clean_text:
            clean_text = text

        # Determine active voice (override via mood if provided, else base)
        active_voice = state.voice_override if state.voice_override else profile.voice_id
        resolved_voice = self.get_voice_tensor(active_voice)
        
        # Combine profile base speed with state relative speed
        target_speed = profile.base_speed * state.speed
        speed_clamped = max(0.5, min(2.0, target_speed))

        logger.info(
            f"Kokoro synthesis call: voice={active_voice} state={state.emotional_delivery} "
            f"base_spd={profile.base_speed:.2f} style_mult={state.speed:.2f} "
            f"eff_spd={speed_clamped:.4f} sent_pause={state.sentence_pause:.2f}s "
            f"clause_pause={state.clause_pause:.2f}s"
        )
        
        samples, sample_rate = self._kokoro.create(
            clean_text,
            voice=resolved_voice,
            speed=speed_clamped,
            lang=profile.language,
            trim=True,
            sentence_pause=state.sentence_pause,
            clause_pause=state.clause_pause,
        )
        
        # Audio safety normalization / limiter to prevent clipping
        if len(samples) > 0:
            import numpy as np
            peak = float(np.max(np.abs(samples)))
            if peak > 0.95:
                samples = (samples / peak) * 0.95

            # Cadence pause shaping: append trailing sentence pause silence to genuinely separate sentences in playback
            if state.sentence_pause > 0:
                pause_samples = int(state.sentence_pause * sample_rate)
                if pause_samples > 0:
                    samples = np.concatenate([samples, np.zeros(pause_samples, dtype=np.float32)])

        return samples, sample_rate

    def warm_search_fillers(
        self,
        state: Optional[VoiceState] = None,
        profile: Optional[VoiceProfile] = None,
        phrases: Optional[List[str]] = None,
    ) -> List[Tuple[Any, int]]:
        """
        Pre-synthesize short in-character search filler clips in RAM so uncached web
        searches can play zero-latency feedback immediately.
        """
        import numpy as np
        target_profile = profile or VoiceProfile()
        target_state = state or VoiceState(
            speed=1.0,
            sentence_pause=0.15,
            clause_pause=0.05,
            emotional_delivery="curious",
        )
        filler_phrases = phrases or self.DEFAULT_SEARCH_FILLERS
        clips: List[Tuple[Any, int]] = []
        for phrase in filler_phrases:
            if not phrase or not phrase.strip():
                continue
            try:
                audio_data, sr = self.synthesize(phrase.strip(), target_state, target_profile)
                if audio_data is not None and len(audio_data) > 0:
                    min_samples = int(0.55 * sr)
                    if len(audio_data) < min_samples:
                        pad = np.zeros(min_samples - len(audio_data), dtype=np.float32)
                        audio_data = np.concatenate([audio_data, pad])
                    clips.append((audio_data, sr))
            except Exception as exc:
                logger.warning("Failed to pre-synthesize search filler '%s': %s", phrase, exc)
        self._filler_clips = clips
        self._last_filler_idx = -1
        logger.info("Pre-cached %d search filler clip(s) in RAM (%s).", len(clips), target_profile.voice_id)
        return clips

    def get_random_filler_clip(self) -> Optional[Tuple[Any, int]]:
        """Return a pre-cached (audio_array, sample_rate) filler clip without repeating back-to-back."""
        if not self._filler_clips:
            return None
        if len(self._filler_clips) == 1:
            return self._filler_clips[0]
        indices = [i for i in range(len(self._filler_clips)) if i != self._last_filler_idx]
        idx = random.choice(indices)
        self._last_filler_idx = idx
        return self._filler_clips[idx]

class VoiceAdapter:
    """Translates Nomad's emotional state into concrete TTS parameters."""
    
    def __init__(self, config=None):
        from src.mood.style_controller import StyleController
        self._style_controller = StyleController(config=config)
        # Authoritative delivery targets synchronized with StyleController
        self._mood_targets: Dict[Mood, VoiceState] = {
            m: VoiceState(
                speed=self._style_controller.get_delivery_profile(m, 1.0).speed,
                pitch=self._style_controller.get_delivery_profile(m, 1.0).pitch,
                energy=self._style_controller.get_delivery_profile(m, 1.0).energy,
                sentence_pause=self._style_controller.get_delivery_profile(m, 1.0).sentence_pause,
                clause_pause=self._style_controller.get_delivery_profile(m, 1.0).clause_pause,
                intensity=1.0,
                emotional_delivery=m.name.lower(),
            )
            for m in Mood
        }

    def get_voice_state(self, mood: Mood, intensity: float) -> VoiceState:
        """
        Interpolate between CASUAL_RELAXED and target delivery state based on deterministic intensity.
        Ensures a continuous delivery scale rather than discrete voice jumps.
        """
        i = max(0.0, min(1.0, float(intensity)))
        style_profile = self._style_controller.get_delivery_profile(mood, i)
        
        return VoiceState(
            speed=style_profile.speed,
            pitch=style_profile.pitch,
            energy=style_profile.energy,
            intensity=i,
            emotional_delivery=mood.name.lower(),
            sentence_pause=style_profile.sentence_pause,
            clause_pause=style_profile.clause_pause
        )

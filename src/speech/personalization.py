"""
Speech Personalization Module

Responsibility: High-confidence post-STT corrections and speech profiling
tailored to the enrolled user's speaking style and vocabulary.
Only explicit, safe, whole-word corrections are permitted.
"""

import re
import logging
from typing import Dict, Optional
from src.speech.stt import TranscriptionQuality, TranscriptionResult

logger = logging.getLogger("nomad.SpeechPersonalization")

class SpeechPersonalizer:
    """
    Applies explicit high-confidence corrections to STT output.
    Guarantees:
    - Ordinary speech remains untouched.
    - Only whole-word boundaries are matched.
    - Rejects low-confidence or empty transcriptions.
    - Configurable via settings.json and user profile.
    """

    def __init__(self, config = None, user_profile = None):
        self.config = config
        self.user_profile = user_profile
        self._compiled_rules: Dict[re.Pattern, str] = {}
        self.reload_rules()

    @property
    def is_enabled(self) -> bool:
        if self.config:
            return bool(self.config.get("speech.personalization.enabled", True))
        return True

    def reload_rules(self):
        """Build regex rules from config and user profile."""
        self._compiled_rules.clear()

        corrections: Dict[str, str] = {
            "node pad": "Notepad",
            "nodepad": "Notepad",
            "vs cord": "VS Code",
            "vs code": "VS Code",
            "v s code": "VS Code",
            "rem": "RAM",
            "rems": "RAM"
        }

        # 1. Load from config
        if self.config:
            cfg_corrections = self.config.get("speech.personalization.corrections", {})
            if isinstance(cfg_corrections, dict):
                corrections.update(cfg_corrections)

        # 2. Load from UserProfile if available
        if self.user_profile and hasattr(self.user_profile, "get_speech_corrections"):
            profile_corrections = self.user_profile.get_speech_corrections()
            if isinstance(profile_corrections, dict):
                corrections.update(profile_corrections)

        # Compile whole-word regexes
        for variant, canonical in corrections.items():
            if not variant or not canonical or variant.strip() == canonical.strip():
                continue
            # Whole word boundary, case-insensitive
            pattern = re.compile(rf"\b{re.escape(variant.strip())}\b", re.IGNORECASE)
            self._compiled_rules[pattern] = canonical.strip()

        logger.debug(f"Loaded {len(self._compiled_rules)} personalization correction rules.")

    def add_correction(self, variant: str, canonical: str):
        """Explicitly add a correction rule at runtime."""
        if variant and canonical and variant.strip() != canonical.strip():
            pattern = re.compile(rf"\b{re.escape(variant.strip())}\b", re.IGNORECASE)
            self._compiled_rules[pattern] = canonical.strip()

    def apply_corrections(self, text: str) -> str:
        """Apply correction rules to a raw string."""
        if not self.is_enabled or not text:
            return text
        corrected_text = text
        for pattern, canonical in self._compiled_rules.items():
            if pattern.search(corrected_text):
                corrected_text = pattern.sub(canonical, corrected_text)
        return corrected_text

    def personalize(self, result: TranscriptionResult) -> TranscriptionResult:
        """
        Apply personalization rules to a TranscriptionResult.
        Modifies text only if enabled, transcription is not empty, and has high confidence.
        """
        if not self.is_enabled or result.is_empty or not result.is_high_confidence:
            return result

        original_text = result.text
        corrected_text = self.apply_corrections(original_text)

        if corrected_text != original_text:
            logger.info(f"Personalization applied: '{original_text}' -> '{corrected_text}'")
            return TranscriptionResult(
                text=corrected_text,
                language=result.language,
                duration=result.duration,
                avg_logprob=result.avg_logprob,
                quality=result.quality
            )

        return result

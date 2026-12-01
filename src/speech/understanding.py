from enum import Enum, auto
from dataclasses import dataclass
import logging
from typing import Optional, Tuple

from src.speech.stt import TranscriptionResult, TranscriptionQuality
from src.ai.greeting import GreetingIntentDetector
from src.speech.orchestrator import VoiceState

logger = logging.getLogger("nomad.SpeechUnderstanding")

class IntentCategory(Enum):
    GREETING = auto()
    WAKE = auto()
    GREETING_AND_QUERY = auto()
    QUERY = auto()
    LOW_CONFIDENCE = auto()
    NOISE = auto()
    UNKNOWN = auto()

@dataclass
class UnderstandingContext:
    transcription: TranscriptionResult
    duration_seconds: float
    current_state: VoiceState
    peak_rms: float = 0.0

class SpeechUnderstandingEngine:
    def __init__(self, wake_phrases: list[str]):
        self.wake_phrases = [wp.lower() for wp in wake_phrases]
        self.greeting_detector = GreetingIntentDetector()
        
    def _is_wake(self, text: str) -> Tuple[bool, bool]:
        import string
        import re
        import difflib
        
        norm = text.lower().translate(str.maketrans('', '', string.punctuation))
        norm = re.sub(r'\s+', ' ', norm).strip()
        t_words = norm.split()
        if not t_words:
            return False, False
        
        # Check longer phrases first so multi-word wake phrases are evaluated before single words
        sorted_phrases = sorted(self.wake_phrases, key=lambda p: len(p.split()), reverse=True)
        
        for wp in sorted_phrases:
            if wp == norm:
                return True, False
                
            wp_words = wp.split()
            wp_len = len(wp_words)
            wp_str = "".join(wp_words)
            
            # Multi-word wake phrases (e.g. "hey nomad", "okay nomad")
            if wp_len > 1:
                for window_size in [wp_len, wp_len + 1]:
                    if window_size > len(t_words):
                        continue
                    # Only check the beginning of the sentence (first 3 positions)
                    for i in range(min(3, len(t_words) - window_size + 1)):
                        window_str = "".join(t_words[i:i+window_size])
                        ratio = difflib.SequenceMatcher(None, window_str, wp_str).ratio()
                        if ratio >= 0.85:
                            has_extra = len(t_words) > (i + window_size)
                            return True, has_extra
            else:
                # Single-word wake phrase (e.g. "nomad")
                # Safeguards against conversational false activations:
                # 1. Single word MUST be at start of utterance (i == 0) or preceded only by brief interjections ("oh", "ah", "yo")
                # 2. Strict matching ratio (>= 0.90)
                for window_size in [1, 2]:
                    if window_size > len(t_words):
                        continue
                    for i in range(min(2, len(t_words) - window_size + 1)):
                        if i > 0 and t_words[0] not in ("oh", "ah", "yo"):
                            continue
                        window_str = "".join(t_words[i:i+window_size])
                        ratio = difflib.SequenceMatcher(None, window_str, wp_str).ratio()
                        is_match = (ratio >= 0.90) or (window_str in (wp, wp + "s"))
                        if is_match:
                            has_extra = len(t_words) > (i + window_size)
                            return True, has_extra
        return False, False

    def process(self, context: UnderstandingContext) -> IntentCategory:
        res = context.transcription

        # 1. Reject obvious noise (empty)
        if res.is_empty:
            return IntentCategory.NOISE

        text = res.text

        # 2. Check Wake Phrases first (Intentional user wake should never be blocked by low confidence)
        is_wake, wake_has_content = self._is_wake(text)
        if is_wake:
            if wake_has_content:
                return IntentCategory.GREETING_AND_QUERY
            return IntentCategory.WAKE

        # 3. Check Greetings
        greeting_intent, greeting_has_content = self.greeting_detector.detect_greeting(text)
        if greeting_intent:
            if greeting_has_content:
                return IntentCategory.GREETING_AND_QUERY
            return IntentCategory.GREETING

        # 4. Check LOW CONFIDENCE and multi-factor hallucination filtering for queries
        logprob = getattr(res, 'avg_logprob', 0.0)
        is_low_confidence = res.quality == TranscriptionQuality.LOW_CONFIDENCE

        if is_low_confidence:
            # Check if transcription contains obvious domain keywords despite low confidence
            lower_text = text.lower()
            domain_keywords = ("cpu", "ram", "disk", "battery", "network", "system", "time", "date", "nomad")
            if any(k in lower_text for k in domain_keywords) and len(text.strip().split()) >= 1:
                logger.info(f"Low confidence transcription salvaged via domain keyword match: '{text}' (logprob {logprob})")
                return IntentCategory.QUERY

            # Reject as NOISE only if it is genuinely a micro-transient (both very short and very quiet)
            if context.duration_seconds < 0.6 and context.peak_rms < 0.005:
                logger.info(f"Rejecting as NOISE (duration {context.duration_seconds:.2f}s, rms {context.peak_rms:.4f}, logprob {logprob if logprob is not None else 'None'})")
                return IntentCategory.NOISE
            else:
                return IntentCategory.LOW_CONFIDENCE

        # High confidence, but if it's very short and low RMS, it might be a weird Whisper artifact
        if context.duration_seconds < 0.3 and context.peak_rms < 0.004:
            logger.info("Rejecting short weak signal as NOISE despite good STT confidence.")
            return IntentCategory.NOISE

        # 5. It's a regular query (if we are in ACTIVE_CONVERSATION, it's valid)
        return IntentCategory.QUERY


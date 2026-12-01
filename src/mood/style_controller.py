"""
Style Controller Module

Responsibility: Translates Nomad's emotional state into rich conversational
delivery states and acoustic timing parameters (speed, sentence pause, clause pause).
Provides expressive conversational dynamics with task-first groundedness.
"""

from enum import Enum
from dataclasses import dataclass
from typing import Dict, Optional, Any

from src.mood.emotional_state import Mood
from src.core.config import ConfigManager


class DeliveryState(Enum):
    BRIGHT_ENTHUSIASTIC = "BRIGHT_ENTHUSIASTIC"
    CASUAL_RELAXED = "CASUAL_RELAXED"
    CURIOUS_ATTENTIVE = "CURIOUS_ATTENTIVE"
    PLAYFUL_TEASING = "PLAYFUL_TEASING"
    SHY_FLUSTERED = "SHY_FLUSTERED"
    CALM_REASSURING = "CALM_REASSURING"
    SERIOUS_THOUGHTFUL = "SERIOUS_THOUGHTFUL"
    SOFTSPOKEN_REFLECTIVE = "SOFTSPOKEN_REFLECTIVE"


@dataclass
class DeliveryProfile:
    """Acoustic timing and prompt delivery specification for a delivery state."""
    state: DeliveryState
    speed: float
    sentence_pause: float
    clause_pause: float
    prompt_instruction: str
    pitch: float = 1.0
    energy: float = 1.0


# Standard delivery targets for Nomad
DEFAULT_DELIVERY_PROFILES: Dict[DeliveryState, DeliveryProfile] = {
    DeliveryState.BRIGHT_ENTHUSIASTIC: DeliveryProfile(
        state=DeliveryState.BRIGHT_ENTHUSIASTIC,
        speed=1.12,
        sentence_pause=0.14,
        clause_pause=0.06,
        pitch=1.10,
        energy=1.20,
        prompt_instruction="Speak with bright, upbeat energy and quick, eager pacing. Radiate genuine enthusiasm.",
    ),
    DeliveryState.CASUAL_RELAXED: DeliveryProfile(
        state=DeliveryState.CASUAL_RELAXED,
        speed=1.02,
        sentence_pause=0.20,
        clause_pause=0.08,
        pitch=1.00,
        energy=1.00,
        prompt_instruction="Speak casually, naturally, and warmly, like chatting with an easygoing close friend.",
    ),
    DeliveryState.CURIOUS_ATTENTIVE: DeliveryProfile(
        state=DeliveryState.CURIOUS_ATTENTIVE,
        speed=1.05,
        sentence_pause=0.18,
        clause_pause=0.08,
        pitch=1.05,
        energy=1.10,
        prompt_instruction="Sound engaged, intrigued, and attentive, leaning in with genuine curiosity.",
    ),
    DeliveryState.PLAYFUL_TEASING: DeliveryProfile(
        state=DeliveryState.PLAYFUL_TEASING,
        speed=1.09,
        sentence_pause=0.16,
        clause_pause=0.08,
        pitch=1.08,
        energy=1.15,
        prompt_instruction="Adopt a lively, playfully teasing cadence with gentle humor and wry warmth.",
    ),
    DeliveryState.SHY_FLUSTERED: DeliveryProfile(
        state=DeliveryState.SHY_FLUSTERED,
        speed=0.98,
        sentence_pause=0.22,
        clause_pause=0.10,
        pitch=1.06,
        energy=0.95,
        prompt_instruction="Sound slightly flustered, bashful, and endearing, caught off-guard by a compliment or warmth.",
    ),
    DeliveryState.CALM_REASSURING: DeliveryProfile(
        state=DeliveryState.CALM_REASSURING,
        speed=0.95,
        sentence_pause=0.25,
        clause_pause=0.10,
        pitch=0.95,
        energy=0.85,
        prompt_instruction="Deliver with steady, gentle reassurance, grounded presence, and soothing warmth.",
    ),
    DeliveryState.SERIOUS_THOUGHTFUL: DeliveryProfile(
        state=DeliveryState.SERIOUS_THOUGHTFUL,
        speed=0.97,
        sentence_pause=0.26,
        clause_pause=0.10,
        pitch=0.98,
        energy=1.00,
        prompt_instruction="Focus with sharp, direct clarity and thoughtful precision, dropping playfulness.",
    ),
    DeliveryState.SOFTSPOKEN_REFLECTIVE: DeliveryProfile(
        state=DeliveryState.SOFTSPOKEN_REFLECTIVE,
        speed=0.92,
        sentence_pause=0.28,
        clause_pause=0.12,
        pitch=0.92,
        energy=0.75,
        prompt_instruction="Speak in a soft, reflective, intimate tone with gentle breathing room between thoughts.",
    ),
}

# Mapping of emotional state Mood to DeliveryState
MOOD_TO_DELIVERY: Dict[Mood, DeliveryState] = {
    Mood.NEUTRAL: DeliveryState.CASUAL_RELAXED,
    Mood.CONTENT: DeliveryState.CASUAL_RELAXED,
    Mood.HAPPY: DeliveryState.BRIGHT_ENTHUSIASTIC,
    Mood.EXCITED: DeliveryState.BRIGHT_ENTHUSIASTIC,
    Mood.SURPRISED: DeliveryState.BRIGHT_ENTHUSIASTIC,
    Mood.AMUSED: DeliveryState.PLAYFUL_TEASING,
    Mood.PLAYFUL: DeliveryState.PLAYFUL_TEASING,
    Mood.CURIOUS: DeliveryState.CURIOUS_ATTENTIVE,
    Mood.SHY: DeliveryState.SHY_FLUSTERED,
    Mood.FLUSTERED: DeliveryState.SHY_FLUSTERED,
    Mood.CALM: DeliveryState.CALM_REASSURING,
    Mood.CONCERNED: DeliveryState.CALM_REASSURING,
    Mood.CONFIDENT: DeliveryState.SERIOUS_THOUGHTFUL,
    Mood.FOCUSED: DeliveryState.SERIOUS_THOUGHTFUL,
    Mood.FRUSTRATED: DeliveryState.SERIOUS_THOUGHTFUL,
    Mood.IRRITATED: DeliveryState.SERIOUS_THOUGHTFUL,
    Mood.ANGRY: DeliveryState.SERIOUS_THOUGHTFUL,
    Mood.RESENTFUL: DeliveryState.SERIOUS_THOUGHTFUL,
    Mood.DARK: DeliveryState.SERIOUS_THOUGHTFUL,
    Mood.MENACING: DeliveryState.SERIOUS_THOUGHTFUL,
    Mood.SAD: DeliveryState.SOFTSPOKEN_REFLECTIVE,
    Mood.DISAPPOINTED: DeliveryState.SOFTSPOKEN_REFLECTIVE,
    Mood.NOSTALGIC: DeliveryState.SOFTSPOKEN_REFLECTIVE,
}


class StyleController:
    """
    Coordinates Nomad's expressive delivery states and acoustic timing.
    Supports intensity interpolation and optional config-driven overrides.
    """

    def __init__(self, config: Optional[ConfigManager] = None):
        self._config = config
        self._profiles: Dict[DeliveryState, DeliveryProfile] = dict(DEFAULT_DELIVERY_PROFILES)
        self._load_config_overrides()

    def _load_config_overrides(self):
        """Optionally load delivery profile overrides from configuration."""
        if not self._config:
            return
        overrides = self._config.get("speech.delivery_profiles", {})
        if not isinstance(overrides, dict):
            return

        for state_key, vals in overrides.items():
            try:
                state = DeliveryState(state_key)
                if state in self._profiles and isinstance(vals, dict):
                    curr = self._profiles[state]
                    self._profiles[state] = DeliveryProfile(
                        state=state,
                        speed=float(vals.get("speed", curr.speed)),
                        sentence_pause=float(vals.get("sentence_pause", curr.sentence_pause)),
                        clause_pause=float(vals.get("clause_pause", curr.clause_pause)),
                        prompt_instruction=str(vals.get("prompt_instruction", curr.prompt_instruction)),
                        pitch=float(vals.get("pitch", curr.pitch)),
                        energy=float(vals.get("energy", curr.energy)),
                    )
            except (ValueError, KeyError):
                continue

    def get_delivery_state(self, mood: Mood) -> DeliveryState:
        """Resolve a Mood enum into a DeliveryState."""
        return MOOD_TO_DELIVERY.get(mood, DeliveryState.CASUAL_RELAXED)

    def get_profile_by_state(self, state: DeliveryState) -> DeliveryProfile:
        """Retrieve the configured baseline DeliveryProfile for a given DeliveryState."""
        return self._profiles.get(state, self._profiles[DeliveryState.CASUAL_RELAXED])

    def compute_effective_speed(self, base_speed: float, style_speed: float) -> float:
        """
        Compute the final effective speed passed to Kokoro:
            effective_speed = clamp(0.5, 2.0, base_speed * style_speed)
        """
        return max(0.5, min(2.0, round(base_speed * style_speed, 4)))

    def get_delivery_profile(self, target: Any, intensity: float = 0.0) -> DeliveryProfile:
        """
        Interpolate between CASUAL_RELAXED and target delivery state based on intensity.
        Target can be a Mood enum or a DeliveryState enum.
        At intensity=0.0, returns CASUAL_RELAXED baseline.
        At intensity=1.0, returns full target profile.
        """
        if isinstance(target, DeliveryState):
            target_state = target
        elif isinstance(target, Mood):
            target_state = self.get_delivery_state(target)
        else:
            target_state = DeliveryState.CASUAL_RELAXED

        target_profile = self._profiles.get(target_state, self._profiles[DeliveryState.CASUAL_RELAXED])
        base_profile = self._profiles[DeliveryState.CASUAL_RELAXED]

        i = max(0.0, min(1.0, float(intensity)))

        interpolated_speed = base_profile.speed + (target_profile.speed - base_profile.speed) * i
        interpolated_sent_pause = base_profile.sentence_pause + (target_profile.sentence_pause - base_profile.sentence_pause) * i
        interpolated_clause_pause = base_profile.clause_pause + (target_profile.clause_pause - base_profile.clause_pause) * i
        interpolated_pitch = base_profile.pitch + (target_profile.pitch - base_profile.pitch) * i
        interpolated_energy = base_profile.energy + (target_profile.energy - base_profile.energy) * i

        # For prompt instruction, use target if intensity is noticeable, else casual
        instruction = target_profile.prompt_instruction if i >= 0.25 else base_profile.prompt_instruction

        return DeliveryProfile(
            state=target_state if i >= 0.25 else DeliveryState.CASUAL_RELAXED,
            speed=interpolated_speed,
            sentence_pause=interpolated_sent_pause,
            clause_pause=interpolated_clause_pause,
            prompt_instruction=instruction,
            pitch=interpolated_pitch,
            energy=interpolated_energy,
        )

"""
Mood Engine Module

Responsibility: Evaluates inputs to decide and transition the AI's emotional state.
"""

import time
import logging
from typing import Optional, List, Tuple

from src.mood.emotional_state import EmotionalState, Mood
from src.core.events import EventBus
from src.core.config import ConfigManager

logger = logging.getLogger("nomad.MoodEngine")

# Momentum-based mood families (progressions from low to high intensity)
MOOD_FAMILIES = {
    "positive": [Mood.CONTENT, Mood.HAPPY, Mood.EXCITED, Mood.PLAYFUL],
    "curiosity": [Mood.CURIOUS, Mood.FOCUSED],
    "empathy": [Mood.CALM, Mood.CONCERNED, Mood.SAD],
    "frustration": [Mood.FOCUSED, Mood.IRRITATED, Mood.FRUSTRATED, Mood.ANGRY],
    "dark": [Mood.DARK, Mood.MENACING],
    "bashful": [Mood.SHY, Mood.FLUSTERED],
}

class MoodEngine:
    """Core logic for calculating and shifting mood."""

    def __init__(self, config: Optional[ConfigManager] = None, event_bus: Optional[EventBus] = None):
        self.state = EmotionalState(last_updated=time.time())
        self._config = config
        self._event_bus = event_bus
        self._decay_rate_per_minute = self._config.get("mood.decay_rate", 0.1) if self._config else 0.1

    def process_interaction(self, user_text: str):
        """Evaluate internal/external stimulus to update the mood."""
        self._apply_decay()

        text = user_text.lower()
        signal, intensity_delta = self._analyze_signal(text)

        if signal:
            self._apply_signal(signal, intensity_delta)

    def _analyze_signal(self, text: str) -> Tuple[Optional[str], float]:
        """Detect conversational signals and their weight."""
        # Bashful / flustered signal (compliments and romantic-comedy dynamic triggers)
        if any(w in text for w in [
            "cute", "blush", "pretty", "adorable", "flustered", "you're cute",
            "you are cute", "you look great", "you look nice", "love you",
            "like you so much", "you're sweet", "you are sweet", "you're wonderful"
        ]):
            return "bashful", 0.25
        elif any(w in text for w in ["angry", "frustrated", "annoyed", "stupid", "hate", "mad", "broken"]):
            return "frustration", 0.15
        elif any(w in text for w in ["sad", "depressed", "overwhelmed", "crying", "bad day", "struggling", "anxious", "remember when", "meaning of life"]):
            return "empathy", 0.20
        elif any(w in text for w in ["yay", "awesome", "amazing", "excited", "love this", "fantastic", "fixed", "success", "tease", "silly", "joke", "kidding"]):
            return "positive", 0.20
        elif any(w in text for w in ["what if", "interesting", "weird", "bizarre", "fascinating", "debug", "architecture", "algorithm", "code", "implementation"]):
            return "curiosity", 0.15
        elif any(w in text for w in ["evil", "destroy", "dark", "shadow", "villain"]):
            return "dark", 0.20
        return None, 0.0

    def _apply_signal(self, signal: str, delta: float):
        """Update mood state based on signal momentum."""
        family = MOOD_FAMILIES.get(signal, [])
        if not family:
            return

        current_mood = self.state.mood

        if current_mood in family:
            # We are already in the right family. Increase intensity and potentially upgrade mood.
            new_intensity = self.state.intensity + delta
            
            # Find current index
            idx = family.index(current_mood)
            
            # If intensity crosses a threshold (e.g., 0.7) and we aren't at the max mood, upgrade
            if new_intensity > 0.7 and idx < len(family) - 1:
                self._transition(family[idx + 1], 0.4) # Transition to next mood, drop intensity slightly to give room to grow
            else:
                self._increase_intensity(delta)
        else:
            # We are in a different family or neutral. Transition to the entry mood of this family.
            # Base entry intensity depends on the signal strength, but starts low.
            entry_mood = family[0]
            
            # If coming from a conflicting high-intensity state, we might pass through CALM/CONTENT first,
            # but for simplicity, we'll just switch to the entry mood of the new family with low intensity.
            # Example: FRUSTRATED 0.8 -> positive signal -> CONTENT 0.3
            self._transition(entry_mood, 0.3 + (delta / 2.0))

    def get_current_mood(self) -> str:
        """Return the active emotional descriptor."""
        return self.state.mood.value

    def _apply_decay(self):
        """Decay intensity deterministically based on time elapsed since last update."""
        now = time.time()
        elapsed_minutes = (now - self.state.last_updated) / 60.0
        
        if elapsed_minutes <= 0 or self.state.intensity == 0.0:
            self.state.last_updated = now
            return

        decay_amount = elapsed_minutes * self._decay_rate_per_minute
        new_intensity = max(0.0, self.state.intensity - decay_amount)
        
        old_intensity = self.state.intensity
        self.state.intensity = new_intensity
        self.state.last_updated = now

        if new_intensity == 0.0 and self.state.mood != Mood.NEUTRAL:
            old_mood = self.state.mood
            # Before going to NEUTRAL, we could step down the family, but snapping to NEUTRAL is clean at 0.0.
            self.state.mood = Mood.NEUTRAL
            self._publish_event(old_mood, Mood.NEUTRAL, old_intensity, 0.0)
        elif new_intensity != old_intensity:
            self._publish_event(self.state.mood, self.state.mood, old_intensity, new_intensity)

    def _transition(self, new_mood: Mood, new_intensity: float):
        old_mood = self.state.mood
        old_intensity = self.state.intensity

        self.state.mood = new_mood
        self.state.intensity = min(1.0, max(0.0, new_intensity))
        self.state.last_updated = time.time()
        
        self._publish_event(old_mood, self.state.mood, old_intensity, self.state.intensity)
    
    def _increase_intensity(self, delta: float):
        old_intensity = self.state.intensity
        new_intensity = min(1.0, self.state.intensity + delta)
        
        if new_intensity != old_intensity:
            self.state.intensity = new_intensity
            self.state.last_updated = time.time()
            self._publish_event(self.state.mood, self.state.mood, old_intensity, self.state.intensity)

    def _publish_event(self, old_mood: Mood, new_mood: Mood, old_intensity: float, new_intensity: float):
        if self._event_bus:
            from src.core.events import Event
            event = Event(
                event_name="MOOD_CHANGED",
                source="MoodEngine",
                payload={
                    "old_mood": old_mood.value,
                    "new_mood": new_mood.value,
                    "old_intensity": old_intensity,
                    "new_intensity": new_intensity,
                    "timestamp": self.state.last_updated
                }
            )
            self._event_bus.publish(event)

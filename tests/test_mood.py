"""
Unit tests for the Dynamic Mood Engine.
"""

import time
import unittest
from unittest.mock import MagicMock

from src.mood.emotional_state import EmotionalState, Mood
from src.mood.mood_engine import MoodEngine
from src.core.events import EventBus
from src.ai.prompt_manager import PromptManager


class TestMoodEngine(unittest.TestCase):
    def setUp(self):
        self.event_bus = EventBus()
        self.mock_subscriber = MagicMock()
        self.event_bus.subscribe("MOOD_CHANGED", self.mock_subscriber)
        
        mock_config = MagicMock()
        mock_config.get.return_value = 60.0  # 1.0 decay per second
        
        self.engine = MoodEngine(config=mock_config, event_bus=self.event_bus)

    def test_initial_state(self):
        self.assertEqual(self.engine.state.mood, Mood.NEUTRAL)
        self.assertEqual(self.engine.state.intensity, 0.0)

    def test_positive_momentum(self):
        # First signal enters CONTENT
        self.engine.process_interaction("This is awesome and fantastic!")
        self.assertEqual(self.engine.state.mood, Mood.CONTENT)
        self.assertGreater(self.engine.state.intensity, 0.3)
        
        # Second signal increases intensity in same family, maybe upgrading to HAPPY
        prev_intensity = self.engine.state.intensity
        self.engine.process_interaction("yay")
        
        # If it hasn't upgraded, intensity should just go up
        if self.engine.state.mood == Mood.CONTENT:
            self.assertGreater(self.engine.state.intensity, prev_intensity)

        # Force upgrade by spiking intensity manually for testing logic
        self.engine.state.intensity = 0.8
        self.engine.process_interaction("success")
        self.assertEqual(self.engine.state.mood, Mood.HAPPY)

    def test_dark_emotion(self):
        self.engine.process_interaction("You are a dark villain")
        self.assertEqual(self.engine.state.mood, Mood.DARK)

    def test_frustration_signal(self):
        # We don't mirror user frustration by jumping to ANGRY. 
        # The engine maps "frustration" signal to the FOCUSED -> IRRITATED -> FRUSTRATED -> ANGRY pipeline.
        self.engine.process_interaction("I am angry and this is broken")
        self.assertEqual(self.engine.state.mood, Mood.FOCUSED)
        
        self.engine.state.intensity = 0.8
        self.engine.process_interaction("broken")
        self.assertEqual(self.engine.state.mood, Mood.IRRITATED)

    def test_intensity_clamping(self):
        self.engine.state.mood = Mood.PLAYFUL
        self.engine.state.intensity = 0.95
        self.engine.process_interaction("yay yay yay") # triggers _increase_intensity if we hit end of family
        self.assertLessEqual(self.engine.state.intensity, 1.0)
        
    def test_decay(self):
        self.engine.process_interaction("Awesome!")
        self.assertEqual(self.engine.state.mood, Mood.CONTENT)
        
        self.engine.state.last_updated = time.time() - 2.0  # 2 seconds ago
        
        self.engine.process_interaction("Just testing")
        self.assertEqual(self.engine.state.mood, Mood.NEUTRAL)
        self.assertEqual(self.engine.state.intensity, 0.0)

class TestPromptManagerMoodInjection(unittest.TestCase):
    def setUp(self):
        self.pm = PromptManager(system_instruction="You are Nomad.")

    def test_neutral_mood_not_injected(self):
        state = EmotionalState(mood=Mood.NEUTRAL, intensity=0.0)
        prompt = self.pm.build_system_prompt({"mood": state})
        self.assertNotIn("Current Mood", prompt)

    def test_dark_mood_injected(self):
        state = EmotionalState(mood=Mood.DARK, intensity=0.7)
        prompt = self.pm.build_system_prompt({"mood": state})
        self.assertIn("DARK (Intensity: 0.70)", prompt)
        self.assertIn("ominous", prompt)

if __name__ == "__main__":
    unittest.main()

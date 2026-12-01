"""
Unit tests for the VoiceAdapter and VoiceState architecture.
Validates deterministic mapping, intensity interpolation, clamping, and independent state.
"""

import unittest
from src.mood.emotional_state import Mood
from src.speech.tts import VoiceAdapter, VoiceState

class TestVoiceAdapter(unittest.TestCase):
    def setUp(self):
        self.adapter = VoiceAdapter()

    def test_neutral_state(self):
        state = self.adapter.get_voice_state(Mood.NEUTRAL, 0.0)
        self.assertEqual(state.speed, 1.02)
        self.assertEqual(state.pitch, 1.0)
        self.assertEqual(state.energy, 1.0)

    def test_zero_intensity_is_neutral(self):
        # Even if mood is EXTREME, 0 intensity should return neutral delivery
        state = self.adapter.get_voice_state(Mood.ANGRY, 0.0)
        self.assertEqual(state.speed, 1.02)
        self.assertEqual(state.pitch, 1.0)
        self.assertEqual(state.energy, 1.0)

    def test_intensity_interpolation(self):
        # HAPPY target in StyleController is speed=1.12, pitch=1.10, energy=1.20
        # At 0.5 intensity, it should be precisely halfway between 1.02 and 1.12 (1.07)
        state = self.adapter.get_voice_state(Mood.HAPPY, 0.5)
        self.assertAlmostEqual(state.speed, 1.07)
        self.assertAlmostEqual(state.pitch, 1.05)
        self.assertAlmostEqual(state.energy, 1.1)

    def test_intensity_clamping(self):
        # Exceeding 1.0 should clamp to target maximums
        state1 = self.adapter.get_voice_state(Mood.EXCITED, 1.0)
        state2 = self.adapter.get_voice_state(Mood.EXCITED, 1.5)
        self.assertEqual(state1.speed, state2.speed)
        self.assertEqual(state1.pitch, state2.pitch)
        self.assertEqual(state1.energy, state2.energy)

        # Negative intensity should clamp to 0.0 (neutral)
        state3 = self.adapter.get_voice_state(Mood.SAD, -0.5)
        self.assertEqual(state3.speed, 1.02)

    def test_different_mood_targets(self):
        # Ensure that SAD and EXCITED map to distinct dimensions
        sad_state = self.adapter.get_voice_state(Mood.SAD, 1.0)
        exc_state = self.adapter.get_voice_state(Mood.EXCITED, 1.0)
        
        self.assertLess(sad_state.speed, 1.02)
        self.assertGreater(exc_state.speed, 1.02)
        
        self.assertLess(sad_state.energy, 1.0)
        self.assertGreater(exc_state.energy, 1.0)

    def test_dark_moods(self):
        # Check specific mapping for dark/fictional states
        dark = self.adapter.get_voice_state(Mood.DARK, 1.0)
        menacing = self.adapter.get_voice_state(Mood.MENACING, 1.0)
        
        self.assertLess(dark.speed, 1.0)
        self.assertLess(dark.pitch, 1.0)
        self.assertLess(menacing.speed, 1.0)
        # Menacing is slightly higher energy than dark, but slower
        self.assertGreaterEqual(menacing.energy, 1.0)

if __name__ == "__main__":
    unittest.main()

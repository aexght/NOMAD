"""
Tests for the Shape-Shifting Nomad Presence System (Sprint 4X).

Validates ShapeState, mood → shape mapping, intensity interpolation,
controller message handling, and state recomputation.
"""

import unittest
import time
import math

from src.core.config import ConfigManager
from src.core.events import EventBus, Event
from src.core.presence import PresenceManager, PresenceState
from src.mood.emotional_state import Mood
from src.ui.shape.state import ShapeState, Shape
from src.ui.shape.controller import ShapeController, MOOD_SHAPE_MAP, _mood_params


# ── ShapeState ───────────────────────────────────────────────────────────────

class TestShapeState(unittest.TestCase):
    def test_defaults(self):
        s = ShapeState()
        self.assertEqual(s.shape, Shape.CIRCLE)
        self.assertEqual(s.presence, PresenceState.IDLE)
        self.assertEqual(s.mood, Mood.NEUTRAL)
        self.assertAlmostEqual(s.intensity, 0.0)
        self.assertAlmostEqual(s.radius, 20.0)
        self.assertFalse(s.speaking)
        self.assertFalse(s.listening)

    def test_mutation(self):
        s = ShapeState()
        s.shape = Shape.STAR
        s.intensity = 0.85
        self.assertEqual(s.shape, Shape.STAR)
        self.assertAlmostEqual(s.intensity, 0.85)


# ── Mood → Shape mapping ────────────────────────────────────────────────────

class TestMoodShapeMapping(unittest.TestCase):
    def test_all_moods_mapped(self):
        for mood in Mood:
            self.assertIn(mood, MOOD_SHAPE_MAP, f"{mood} missing from MOOD_SHAPE_MAP")

    def test_specific_mappings(self):
        self.assertEqual(MOOD_SHAPE_MAP[Mood.NEUTRAL], Shape.CIRCLE)
        self.assertEqual(MOOD_SHAPE_MAP[Mood.HAPPY], Shape.ROUNDED_SQUARE)
        self.assertEqual(MOOD_SHAPE_MAP[Mood.EXCITED], Shape.STAR)
        self.assertEqual(MOOD_SHAPE_MAP[Mood.PLAYFUL], Shape.BLOB)
        self.assertEqual(MOOD_SHAPE_MAP[Mood.SAD], Shape.DROPLET)
        self.assertEqual(MOOD_SHAPE_MAP[Mood.ANGRY], Shape.IRREGULAR)
        self.assertEqual(MOOD_SHAPE_MAP[Mood.DARK], Shape.CIRCLE)
        self.assertEqual(MOOD_SHAPE_MAP[Mood.MENACING], Shape.DIAMOND)
        self.assertEqual(MOOD_SHAPE_MAP[Mood.SURPRISED], Shape.RING)
        self.assertEqual(MOOD_SHAPE_MAP[Mood.CONFIDENT], Shape.HEXAGON)
        self.assertEqual(MOOD_SHAPE_MAP[Mood.FOCUSED], Shape.DIAMOND)
        self.assertEqual(MOOD_SHAPE_MAP[Mood.FRUSTRATED], Shape.IRREGULAR)


# ── Mood visual parameters ──────────────────────────────────────────────────

class TestMoodParams(unittest.TestCase):
    def test_intensity_affects_brightness(self):
        low = _mood_params(Mood.HAPPY, 0.1)
        high = _mood_params(Mood.HAPPY, 0.9)
        self.assertGreater(high["brightness"], low["brightness"])

    def test_sad_slows_pulse(self):
        p = _mood_params(Mood.SAD, 0.8)
        self.assertLess(p["pulse_speed"], 1.0)

    def test_angry_deformation(self):
        p = _mood_params(Mood.ANGRY, 0.9)
        self.assertGreater(p["deformation"], 0.5)

    def test_dark_low_brightness(self):
        p = _mood_params(Mood.DARK, 0.9)
        self.assertLess(p["brightness"], 0.4)

    def test_excited_high_energy(self):
        p = _mood_params(Mood.EXCITED, 0.9)
        self.assertGreater(p["pulse_speed"], 2.0)
        self.assertGreater(p["movement_speed"], 0.5)

    def test_menacing_hue_shift(self):
        p = _mood_params(Mood.MENACING, 0.8)
        self.assertLess(p["hue_shift"], 0.0)

    def test_neutral_baseline(self):
        p = _mood_params(Mood.NEUTRAL, 0.5)
        self.assertAlmostEqual(p["brightness"], 0.7)
        self.assertAlmostEqual(p["deformation"], 0.0)

    def test_playful_deformation(self):
        p = _mood_params(Mood.PLAYFUL, 0.9)
        self.assertGreater(p["deformation"], 0.5)
        self.assertGreater(p["rotation_speed"], 10.0)

    def test_nostalgic_drift(self):
        p = _mood_params(Mood.NOSTALGIC, 0.5)
        self.assertGreater(p["movement_speed"], 0.0)
        self.assertGreater(p["hue_shift"], 0.0)

    def test_calm_slow_pulse(self):
        p = _mood_params(Mood.CALM, 0.5)
        self.assertLess(p["pulse_speed"], 1.0)


# ── ShapeController message handling (no Tkinter needed) ─────────────────────

class TestShapeControllerLogic(unittest.TestCase):
    """Test controller logic directly without starting Tkinter."""

    def setUp(self):
        self.config = ConfigManager()
        self.config.set("ui.enabled", False)  # prevent Tkinter from starting
        self.event_bus = EventBus()
        self.presence_manager = PresenceManager(config=self.config, event_bus=self.event_bus)
        self.ctrl = ShapeController(self.config, self.presence_manager, self.event_bus)

    def test_apply_presence_message(self):
        self.ctrl._apply_message({"type": "presence", "state": "THINKING"})
        self.assertEqual(self.ctrl.state.presence, PresenceState.THINKING)

    def test_apply_mood_message(self):
        self.ctrl._apply_message({"type": "mood", "mood": "HAPPY", "intensity": 0.7})
        self.assertEqual(self.ctrl.state.mood, Mood.HAPPY)
        self.assertAlmostEqual(self.ctrl.state.intensity, 0.7)

    def test_apply_speaking_message(self):
        self.ctrl._apply_message({"type": "speaking", "value": True})
        self.assertTrue(self.ctrl.state.speaking)
        self.ctrl._apply_message({"type": "speaking", "value": False})
        self.assertFalse(self.ctrl.state.speaking)

    def test_apply_listening_flag(self):
        self.ctrl._apply_message({"type": "presence", "state": "LISTENING"})
        self.assertTrue(self.ctrl.state.listening)
        self.ctrl._apply_message({"type": "presence", "state": "IDLE"})
        self.assertFalse(self.ctrl.state.listening)

    def test_recompute_shape_from_mood(self):
        self.ctrl.state.mood = Mood.HAPPY
        self.ctrl.state.intensity = 0.8
        self.ctrl._recompute_state()
        self.assertEqual(self.ctrl.state.shape, Shape.ROUNDED_SQUARE)

    def test_recompute_excited_shape(self):
        self.ctrl.state.mood = Mood.EXCITED
        self.ctrl.state.intensity = 0.9
        self.ctrl._recompute_state()
        self.assertEqual(self.ctrl.state.shape, Shape.STAR)

    def test_recompute_angry_shape(self):
        self.ctrl.state.mood = Mood.ANGRY
        self.ctrl.state.intensity = 0.8
        self.ctrl._recompute_state()
        self.assertEqual(self.ctrl.state.shape, Shape.IRREGULAR)

    def test_recompute_sad_shape(self):
        self.ctrl.state.mood = Mood.SAD
        self.ctrl.state.intensity = 0.7
        self.ctrl._recompute_state()
        self.assertEqual(self.ctrl.state.shape, Shape.DROPLET)

    def test_recompute_dark_shape(self):
        self.ctrl.state.mood = Mood.DARK
        self.ctrl.state.intensity = 0.9
        self.ctrl._recompute_state()
        self.assertEqual(self.ctrl.state.shape, Shape.CIRCLE)
        self.assertLess(self.ctrl.state.brightness, 0.4)

    def test_recompute_menacing_shape(self):
        self.ctrl.state.mood = Mood.MENACING
        self.ctrl.state.intensity = 0.8
        self.ctrl._recompute_state()
        self.assertEqual(self.ctrl.state.shape, Shape.DIAMOND)

    def test_recompute_thinking_presence(self):
        self.ctrl.state.presence = PresenceState.THINKING
        self.ctrl._recompute_state()
        self.assertGreaterEqual(self.ctrl.state.rotation_speed, 8.0)

    def test_recompute_speaking_presence(self):
        self.ctrl.state.presence = PresenceState.SPEAKING
        self.ctrl._recompute_state()
        self.assertGreaterEqual(self.ctrl.state.pulse_speed, 1.5)

    def test_recompute_error_presence(self):
        self.ctrl.state.presence = PresenceState.ERROR
        self.ctrl._recompute_state()
        self.assertLess(self.ctrl.state.hue_shift, 0.0)
        self.assertGreaterEqual(self.ctrl.state.pulse_speed, 3.0)

    def test_recompute_listening_presence(self):
        self.ctrl.state.presence = PresenceState.LISTENING
        self.ctrl._recompute_state()
        self.assertGreater(self.ctrl.state.scale, 1.0)

    def test_recompute_offline_presence(self):
        self.ctrl.state.presence = PresenceState.OFFLINE
        self.ctrl._recompute_state()
        self.assertAlmostEqual(self.ctrl.state.opacity, 0.0)

    def test_rapid_mood_transitions(self):
        for mood in Mood:
            self.ctrl._apply_message({"type": "mood", "mood": mood.value, "intensity": 0.7})
            self.ctrl._recompute_state()
            self.assertEqual(self.ctrl.state.shape, MOOD_SHAPE_MAP[mood])

    def test_mood_string_with_prefix(self):
        self.ctrl._apply_message({"type": "mood", "mood": "Mood.FRUSTRATED", "intensity": 0.5})
        self.assertEqual(self.ctrl.state.mood, Mood.FRUSTRATED)


# ── Shape vocabulary ─────────────────────────────────────────────────────────

class TestShapeVocabulary(unittest.TestCase):
    def test_shape_count(self):
        self.assertGreaterEqual(len(Shape), 9)

    def test_shapes_are_unique(self):
        values = [s.value for s in Shape]
        self.assertEqual(len(values), len(set(values)))


if __name__ == "__main__":
    unittest.main()

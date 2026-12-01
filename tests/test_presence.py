import unittest
import time
from src.core.presence import PresenceManager, PresenceState
from src.core.events import EventBus, Event

class TestPresenceManager(unittest.TestCase):
    def setUp(self):
        self.bus = EventBus()
        self.presence = PresenceManager(event_bus=self.bus)

    def test_initial_state(self):
        self.assertEqual(self.presence.state, PresenceState.IDLE)
        self.assertEqual(self.presence.previous_state, PresenceState.IDLE)
        
    def test_valid_transitions(self):
        # IDLE -> LISTENING
        self.presence.set_state(PresenceState.LISTENING)
        self.assertEqual(self.presence.state, PresenceState.LISTENING)
        self.assertEqual(self.presence.previous_state, PresenceState.IDLE)
        
        # LISTENING -> PROCESSING
        self.presence.set_state(PresenceState.PROCESSING)
        self.assertEqual(self.presence.state, PresenceState.PROCESSING)
        self.assertEqual(self.presence.previous_state, PresenceState.LISTENING)

        # PROCESSING -> THINKING
        self.presence.set_state(PresenceState.THINKING)
        self.assertEqual(self.presence.state, PresenceState.THINKING)
        
        # THINKING -> SPEAKING
        self.presence.set_state(PresenceState.SPEAKING)
        self.assertEqual(self.presence.state, PresenceState.SPEAKING)
        
        # SPEAKING -> IDLE
        self.presence.set_state(PresenceState.IDLE)
        self.assertEqual(self.presence.state, PresenceState.IDLE)

    def test_invalid_transition_recovery(self):
        # ERROR -> LISTENING should normalize to IDLE then LISTENING (Wait, we only normalize inside set_state by going to IDLE first, then allowing the requested state? No, the code says `self.set_state(IDLE)`, then proceeds to set to the new state. Let's test this behavior.)
        self.presence.set_state(PresenceState.ERROR)
        self.assertEqual(self.presence.state, PresenceState.ERROR)
        
        # From ERROR to SPEAKING (Invalid, must recover through IDLE)
        self.presence.set_state(PresenceState.SPEAKING)
        # It calls IDLE first, so previous_state should be IDLE
        self.assertEqual(self.presence.previous_state, PresenceState.IDLE)
        self.assertEqual(self.presence.state, PresenceState.SPEAKING)

    def test_event_emission(self):
        emitted_events = []
        def on_presence_change(event):
            emitted_events.append(event)
        self.bus.subscribe("PRESENCE_CHANGED", on_presence_change)
        
        self.presence.set_state(PresenceState.LISTENING, reason="Testing")
        self.assertEqual(len(emitted_events), 1)
        
        evt = emitted_events[0]
        self.assertEqual(evt.event_name, "PRESENCE_CHANGED")
        self.assertEqual(evt.payload["previous_state"], "IDLE")
        self.assertEqual(evt.payload["new_state"], "LISTENING")
        self.assertEqual(evt.payload["reason"], "Testing")
        # Ensure no private data
        self.assertNotIn("text", evt.payload)
        
    def test_audio_events_integration(self):
        # Simulate audio starting
        self.bus.publish(Event("AUDIO_STARTED", "AudioPlayer"))
        time.sleep(0.01) # allow event dispatch
        self.assertEqual(self.presence.state, PresenceState.SPEAKING)
        
        # Simulate audio stopping
        self.bus.publish(Event("AUDIO_STOPPED", "AudioPlayer"))
        time.sleep(0.01)
        self.assertEqual(self.presence.state, PresenceState.IDLE)
        
        # Simulate audio error
        self.bus.publish(Event("AUDIO_ERROR", "AudioPlayer"))
        time.sleep(0.01)
        self.assertEqual(self.presence.state, PresenceState.ERROR)
        # Wait for auto-recovery
        time.sleep(0.15)
        self.assertEqual(self.presence.state, PresenceState.IDLE)
        
    def test_user_activity_event(self):
        old_time = self.presence.last_activity_time
        time.sleep(0.01)
        self.bus.publish(Event("USER_ACTIVITY", "UI"))
        time.sleep(0.01)
        self.assertGreater(self.presence.last_activity_time, old_time)
        
    def test_idle_duration(self):
        old_activity = self.presence.last_activity_time
        time.sleep(0.1)
        idle = self.presence.get_idle_duration()
        self.assertGreaterEqual(idle, 0.1)
        
    def test_presence_disabled(self):
        from src.core.config import ConfigManager
        config = ConfigManager()
        config.set("presence.enabled", False)
        
        disabled_presence = PresenceManager(config=config)
        disabled_presence.set_state(PresenceState.LISTENING)
        # State should remain IDLE if disabled
        self.assertEqual(disabled_presence.state, PresenceState.IDLE)

if __name__ == "__main__":
    unittest.main()

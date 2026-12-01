"""
Unit Tests for Terminal Observer — Project Nomad
"""

import io
import unittest
from src.core.events import EventBus, Event
from src.ui.terminal_observer import TerminalObserver


class TestTerminalObserver(unittest.TestCase):
    def setUp(self):
        self.bus = EventBus()
        self.out = io.StringIO()
        self.observer = TerminalObserver(event_bus=self.bus, out=self.out)

    def tearDown(self):
        self.observer.shutdown()

    def _sync(self):
        """Wait for worker thread to process all queued items."""
        self.observer._queue.join()

    def test_startup_banner_rendering(self):
        components = {
            "Audio / VAD": "Online (16kHz)",
            "STT Engine": "Online (tiny.en)",
            "LLM Brain": "Online (Qwen3-4B)",
        }
        self.observer.print_startup_banner(components)
        output = self.out.getvalue()
        
        self.assertIn("PROJECT NOMAD - OFFLINE AI VOICE COMPANION", output)
        self.assertIn("100% Offline & Private", output)
        self.assertIn("Audio / VAD", output)
        self.assertIn("Online (16kHz)", output)
        self.assertIn("STT Engine", output)
        self.assertIn("LLM Brain", output)
        self.assertIn("NOMAD IS LIVE AND OBSERVING", output)

    def test_startup_banner_default_components(self):
        self.observer.print_startup_banner()
        output = self.out.getvalue()
        self.assertIn("Core Stack", output)
        self.assertIn("Initialized", output)

    def test_state_transitions(self):
        states = [
            ("IDLE", "Listening for wake word ('Hey Nomad')..."),
            ("LISTENING", "User speech detected..."),
            ("PROCESSING", "Transcribing speech to text..."),
            ("THINKING", "Thinking and generating response..."),
            ("SPEAKING", "Speaking (audio playback active)..."),
            ("ERROR", "Error occurred (device lost)..."),
            ("OFFLINE", "Nomad offline."),
        ]

        for st, desc_fragment in states:
            self.bus.publish(Event(
                event_name="PRESENCE_CHANGED",
                source="test",
                payload={"new_state": st, "reason": "device lost" if st == "ERROR" else ""}
            ))

        self._sync()
        output = self.out.getvalue()

        for st, desc_fragment in states:
            self.assertIn(f"[{st}]", output)
            self.assertIn(desc_fragment, output)

    def test_duplicate_state_suppression(self):
        # Publish IDLE 3 times in a row
        for _ in range(3):
            self.bus.publish(Event(
                event_name="PRESENCE_CHANGED",
                source="test",
                payload={"new_state": "IDLE"}
            ))
        self._sync()

        output = self.out.getvalue()
        self.assertEqual(output.count("[IDLE]"), 1)

        # Transition to LISTENING and back to IDLE
        self.bus.publish(Event(
            event_name="PRESENCE_CHANGED",
            source="test",
            payload={"new_state": "LISTENING"}
        ))
        self.bus.publish(Event(
            event_name="PRESENCE_CHANGED",
            source="test",
            payload={"new_state": "IDLE"}
        ))
        self._sync()

        output = self.out.getvalue()
        self.assertEqual(output.count("[IDLE]"), 2)
        self.assertEqual(output.count("[LISTENING]"), 1)

    def test_user_spoke_formatting(self):
        self.bus.publish(Event(
            event_name="USER_SPOKE",
            source="test",
            payload={"text": "Hey Nomad, what time is it?"}
        ))
        self._sync()

        output = self.out.getvalue()
        self.assertIn("YOU SAID", output)
        self.assertIn('"Hey Nomad, what time is it?"', output)

    def test_streaming_nomad_chunk_and_reply(self):
        chunks = ["The current ", "time is ", "10:30 AM."]
        for chunk in chunks:
            self.bus.publish(Event(
                event_name="NOMAD_CHUNK",
                source="test",
                payload={"chunk": chunk}
            ))
        
        self.bus.publish(Event(
            event_name="NOMAD_REPLY",
            source="test",
            payload={"text": "The current time is 10:30 AM."}
        ))
        self._sync()

        output = self.out.getvalue()
        self.assertIn("NOMAD SAYS", output)
        self.assertIn("The current time is 10:30 AM.", output)
        # Verify box closure
        self.assertIn("+-----------------------------------------------------", output)

    def test_non_streaming_nomad_reply(self):
        self.bus.publish(Event(
            event_name="NOMAD_REPLY",
            source="test",
            payload={"text": "I am standing by."}
        ))
        self._sync()

        output = self.out.getvalue()
        self.assertIn("NOMAD SAYS", output)
        self.assertIn("I am standing by.", output)

    def test_audio_error_handling(self):
        self.bus.publish(Event(
            event_name="AUDIO_ERROR",
            source="test",
            payload={"reason": "Underflow buffer underrun"}
        ))
        self._sync()

        output = self.out.getvalue()
        self.assertIn("[ERROR]", output)
        self.assertIn("Underflow buffer underrun", output)
        self.assertIn("(recovering)", output)

    def test_thinking_vs_speaking_distinction(self):
        # Distinct semantics: THINKING is generation, SPEAKING is playback
        self.bus.publish(Event(
            event_name="PRESENCE_CHANGED",
            source="test",
            payload={"new_state": "THINKING"}
        ))
        self.bus.publish(Event(
            event_name="PRESENCE_CHANGED",
            source="test",
            payload={"new_state": "SPEAKING"}
        ))
        self._sync()

        output = self.out.getvalue()
        self.assertIn("[THINKING] Thinking and generating response...", output)
        self.assertIn("[SPEAKING] Speaking (audio playback active)...", output)

    def test_shutdown_presentation(self):
        self.observer.print_shutdown()
        output = self.out.getvalue()

        self.assertIn("[SHUTDOWN] Releasing Project Nomad runtime resources...", output)
        self.assertIn("Stopped background Voice Orchestrator", output)
        self.assertIn("Flushed and stopped Audio Player", output)
        self.assertIn("Stopped episodic Memory Extractor queue", output)
        self.assertIn("Project Nomad shut down cleanly. Goodbye!", output)

    def test_worker_thread_lifecycle(self):
        self.assertTrue(self.observer._worker_thread.is_alive())
        self.observer.shutdown()
        self.assertFalse(self.observer._worker_thread.is_alive())


if __name__ == "__main__":
    unittest.main()

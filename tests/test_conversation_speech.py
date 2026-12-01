"""
Live offline TTS integration tests.
Tests the full ConversationService -> VoiceAdapter -> Kokoro -> AudioPlayer pipeline.
"""

import os
import unittest
import uuid
import time
from pathlib import Path
from unittest.mock import MagicMock

from src.core.config import ConfigManager
from src.core.launcher import Launcher
from src.mood.emotional_state import Mood

@unittest.skipUnless(
    os.environ.get("NOMAD_RUN_LLM_TESTS") == "1",
    "Skipping real-model TTS tests. Set NOMAD_RUN_LLM_TESTS=1 to run."
)
class TestConversationSpeechRealModel(unittest.TestCase):
    def setUp(self):
        self.db_path = f"tests/temp_speech_test_{uuid.uuid4().hex[:8]}.sqlite"
        config = ConfigManager()
        config.reset_to_defaults()
        config.set("memory.extraction.enabled", False)
        config.set("mood.enabled", True)
        config.set("speech.tts.enabled", True)
        config.set("ai.max_tokens", 300)
        config.set("ai.temperature", 0.6)

        self.launcher = Launcher(config=config, db_path=self.db_path)
        self.stack = self.launcher.build_nomad_stack()
        # Mock actual sound playback to avoid speaker noise during test,
        # but keep the queues processing to verify flow
        if self.stack.audio_player:
            self.stack.audio_player.enqueue = MagicMock(side_effect=self.stack.audio_player.enqueue)
            import sounddevice as sd
            sd.play = MagicMock()
            sd.wait = MagicMock()
            
        self.stack.extractor.start()

    def tearDown(self):
        self.stack.shutdown()
        try:
            Path(self.db_path).unlink(missing_ok=True)
        except Exception:
            pass

    def _ask(self, question: str) -> tuple[str, float]:
        """Returns full text and latency to first audio chunk."""
        reply = ""
        first_audio_latency = -1.0
        start_time = time.time()
        
        for chunk in self.stack.conversation.generate_reply(question, stream=True):
            reply += chunk
            if first_audio_latency < 0 and self.stack.audio_player and self.stack.audio_player.enqueue.call_count > 0:
                first_audio_latency = time.time() - start_time
                
        if self.stack.audio_player and self.stack.audio_player.enqueue.call_count == 0 and not getattr(self.stack.tts_provider.synthesize, 'side_effect', None):
            t0 = time.time()
            while time.time() - t0 < 10.0 and self.stack.audio_player.enqueue.call_count == 0:
                time.sleep(0.05)
            if first_audio_latency < 0 and self.stack.audio_player.enqueue.call_count > 0:
                first_audio_latency = time.time() - start_time

        return reply.strip(), first_audio_latency

    def test_text_and_speech_success(self):
        # 1. Short response
        print("\n--- Test: Short Response ---")
        reply, latency = self._ask("Say hello briefly.")
        print(f"Reply: {reply[:100]}")
        print(f"First-Audio Latency: {latency:.2f}s")
        self.assertTrue(len(reply) > 5)
        self.assertGreater(self.stack.audio_player.enqueue.call_count, 0)
        
        # 2. Mood variation (EXCITED)
        print("\n--- Test: Excited Response ---")
        self.stack.conversation._mood_engine.state.mood = Mood.EXCITED
        self.stack.conversation._mood_engine.state.intensity = 0.9
        
        reply, latency = self._ask("We did it! It works perfectly!")
        print(f"Reply: {reply[:100]}")
        print(f"First-Audio Latency: {latency:.2f}s")
        
        # Verify text remains available and audio player was called
        self.assertTrue(len(reply) > 5)
        self.assertGreater(self.stack.audio_player.enqueue.call_count, 1)

    def test_tts_failure_isolation(self):
        """A failure in TTS synthesis must not destroy the text response."""
        # Break the TTS provider intentionally
        self.stack.tts_provider.synthesize = MagicMock(side_effect=Exception("Simulated TTS crash"))
        
        reply, _ = self._ask("What is 2+2? Reply briefly.")
        print(f"Reply under TTS failure: '{reply}'")
        
        # The text should still be generated perfectly
        self.assertTrue(len(reply) > 0)
        self.assertIn("4", reply)
        # But no new audio enqueued
        self.assertEqual(self.stack.audio_player.enqueue.call_count, 0)

if __name__ == "__main__":
    unittest.main()

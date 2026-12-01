"""
Integration tests for the complete Voice Loop.
"""

import os
import time
import uuid
import unittest
import numpy as np
from typing import List

import soundfile as sf
from src.core.config import ConfigManager
from src.core.launcher import Launcher
from src.speech.tts import KokoroProvider, VoiceState
from src.speech.orchestrator import VoiceState as VOState
from src.mood.emotional_state import Mood

@unittest.skipUnless(
    os.environ.get("NOMAD_RUN_LLM_TESTS") == "1",
    "Skipping real-model voice loop tests."
)
class TestCompleteVoiceLoop(unittest.TestCase):
    def setUp(self):
        self.db_path = f"tests/temp_voice_loop_{uuid.uuid4().hex[:8]}.sqlite"
        config = ConfigManager()
        config.reset_to_defaults()
        config.set("memory.extraction.enabled", False)
        config.set("mood.enabled", True)
        config.set("speech.tts.enabled", True)
        config.set("speech.stt.enabled", True)
        config.set("speech.stt.model", "base")
        config.set("speech.voice_mode.enabled", True)
        config.set("ai.max_tokens", 100)
        
        self.launcher = Launcher(config=config, db_path=self.db_path)
        self.stack = self.launcher.build_nomad_stack()
        # Mute audio output to prevent speakers blasting, but allow events to fire
        if self.stack.audio_player:
            import sounddevice as sd
            sd.play = lambda *args, **kwargs: None
            sd.wait = lambda *args, **kwargs: None
            
        self.stack.extractor.start()
        
        def on_presence_change(event):
            print(f"[PRESENCE OBSERVER] {event.payload['previous_state']} -> {event.payload['new_state']} ({event.payload['reason']})")
        self.stack.event_bus.subscribe("PRESENCE_CHANGED", on_presence_change)
        
        # Prepare mock audio inputs
        self.audio_samples = self._prepare_test_audio()

    def tearDown(self):
        self.stack.shutdown()
        try:
            os.remove(self.db_path)
            os.remove(self.db_path + "-shm")
            os.remove(self.db_path + "-wal")
        except OSError:
            pass

    def _prepare_test_audio(self) -> dict:
        os.makedirs("tests/audio_voice_loop", exist_ok=True)
        tts = KokoroProvider()
        tts._ensure_loaded()
        
        prompts = {
            "normal": "Hello Nomad, what is your name?",
            "technical": "Can you explain how Faster Whisper works?",
            "frustrated": "I've been trying to fix this frustrating bug for three hours and nothing works!",
            "memory": "My favorite color is deep purple.",
            "empty": ""
        }
        
        samples = {}
        for key, text in prompts.items():
            if not text:
                samples[key] = np.array([], dtype=np.float32)
                continue
                
            path = f"tests/audio_voice_loop/{key}.wav"
            if not os.path.exists(path):
                arr, sr = tts.synthesize(text, VoiceState())
                import scipy.signal
                arr = scipy.signal.resample(arr, int(len(arr) * 16000 / sr))
                sf.write(path, arr, 16000)
            
            arr, sr = sf.read(path, dtype='float32')
            samples[key] = arr
            
        return samples

    def _simulate_voice_turn(self, audio_data: np.ndarray) -> str:
        """Mocks the microphone and runs the orchestrator."""
        orchestrator = self.stack.voice_orchestrator
        
        # Mock mic
        self.stack.microphone.start_recording = lambda: True
        self.stack.microphone.stop_recording = lambda: audio_data
        
        success = orchestrator.start_listening()
        if not success:
            return ""
            
        self.assertEqual(orchestrator.state, VOState.RECORDING)
        
        generator = orchestrator.stop_listening_and_reply()
        if not generator:
            return ""
            
        reply = ""
        for chunk in generator:
            reply += chunk
            
        return reply

    def test_voice_loop_end_to_end(self):
        print("\n--- 1. Normal Conversational Question ---")
        reply = self._simulate_voice_turn(self.audio_samples["normal"])
        print(f"Reply: {reply}")
        self.assertIn("Nomad", reply)
        time.sleep(5)
        
        print("\n--- 2. Technical Question ---")
        reply = self._simulate_voice_turn(self.audio_samples["technical"])
        print(f"Reply: {reply[:100]}...")
        self.assertTrue(len(reply) > 10)
        time.sleep(5)
        
        print("\n--- 3. Emotional/Frustrated Statement ---")
        reply = self._simulate_voice_turn(self.audio_samples["frustrated"])
        print(f"Reply: {reply}")
        mood = self.stack.conversation._mood_engine.state.mood
        print(f"Detected Mood: {mood}")
        # Should push mood towards empathetic or frustrated-alignment
        self.assertNotEqual(mood, Mood.NEUTRAL)
        time.sleep(5)
        
        print("\n--- 4. Stable Personal Preference (Memory) ---")
        self.stack.config.set("memory.extraction.enabled", True)
        reply = self._simulate_voice_turn(self.audio_samples["memory"])
        print(f"Reply: {reply}")
        
        # Wait for extractor to process
        time.sleep(15)
        
        # Test memory retrieval via text
        retrieved = self.stack.memory_manager.retrieve("favorite color", limit=1)
        self.assertTrue(len(retrieved) > 0)
        self.assertIn("purple", retrieved[0]["content"].lower())
        print(f"Stored Memory: {retrieved[0]['content']}")
        
        print("\n--- 5. Silence / Empty Input ---")
        reply = self._simulate_voice_turn(self.audio_samples["empty"])
        self.assertEqual(reply, "")
        self.assertEqual(self.stack.voice_orchestrator.state, VOState.IDLE)
        print("Silence handled correctly.")

if __name__ == "__main__":
    unittest.main()

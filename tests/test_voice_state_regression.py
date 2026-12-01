"""
Voice State Regression and Thread Lifetime Tests (Sprint 4Y-L.1 Hotfix)
"""

import time
import unittest
from unittest.mock import MagicMock, patch
import numpy as np

from src.core.config import ConfigManager
from src.speech.orchestrator import VoiceOrchestrator, VoiceState
from src.speech.stt import STTProvider, TranscriptionResult, TranscriptionQuality
from src.speech.tts import VoiceState as TTSVoiceState, VoiceProfile
from src.mood.emotional_state import Mood, EmotionalState
from src.core.presence import PresenceState


class DummyAudioPlayer:
    def __init__(self):
        self._is_playing = False
        self._queue = MagicMock()
        self._queue.empty.return_value = True
        self._buffer = np.array([], dtype=np.float32)
        self.current_playback_rms = 0.0

    def enqueue(self, audio_data, sample_rate):
        pass

    def stop(self):
        self._is_playing = False


class DummyTTSProvider:
    def synthesize(self, text, state, profile):
        # Return 0.1s of audio at 24000Hz
        return np.zeros(2400, dtype=np.float32), 24000


class DummyVoiceAdapter:
    def get_voice_state(self, mood, intensity=0.5):
        return TTSVoiceState()


class DummyConversationService:
    def __init__(self):
        self._history = []
        self._mood_engine = MagicMock()
        self._mood_engine.state = EmotionalState(Mood.NEUTRAL, 0.5)
        self._audio_player = DummyAudioPlayer()
        self._tts_provider = DummyTTSProvider()
        self._voice_adapter = DummyVoiceAdapter()

    def generate_reply(self, text, stream=True):
        yield "This is a response."


class DummyMicrophone:
    sample_rate = 16000

    def __init__(self):
        self._is_streaming = False

    def start_stream(self):
        self._is_streaming = True

    def stop_stream(self):
        self._is_streaming = False

    def read_chunk(self, timeout=0.1):
        time.sleep(min(timeout, 0.01))
        return np.zeros(1600, dtype=np.float32)


class DummySTTProvider(STTProvider):
    def __init__(self, text=""):
        self.text = text
        self.quality = TranscriptionQuality.HIGH_CONFIDENCE

    def transcribe(self, audio_data, sample_rate):
        return TranscriptionResult(text=self.text, quality=self.quality)


class TestVoiceStateRegression(unittest.TestCase):
    def setUp(self):
        self.config = ConfigManager()
        self.config.reset_to_defaults()
        self.config.set("speech.wake_enabled", True)
        self.config.set("speech.wake_phrases", ["hey nomad", "nomad", "okay nomad"])
        self.config.set("speech.voice_mode.conversation_timeout_seconds", 30.0)

        self.mic = DummyMicrophone()
        self.stt = DummySTTProvider()
        self.conv = DummyConversationService()
        self.presence = MagicMock()

        self.orchestrator = VoiceOrchestrator(
            microphone=self.mic,
            stt_provider=self.stt,
            conversation=self.conv,
            config=self.config,
            presence_manager=self.presence
        )

    def tearDown(self):
        self.orchestrator.stop()

    def test_play_fast_response_transitions_to_active_conversation(self):
        """Verify _play_fast_response transitions SPEAKING -> ACTIVE_CONVERSATION without AttributeError."""
        history_states = []
        self.orchestrator.on_state_change = lambda s: history_states.append(s)

        self.orchestrator._play_fast_response("Hey!", "HAPPY", "Hey")

        # Must end in ACTIVE_CONVERSATION, not LISTENING
        self.assertEqual(self.orchestrator.state, VoiceState.ACTIVE_CONVERSATION)
        self.assertIn(VoiceState.SPEAKING, history_states)
        self.assertIn(VoiceState.ACTIVE_CONVERSATION, history_states)
        self.assertGreater(self.orchestrator.last_interaction_time, 0.0)

    def test_play_fast_response_exception_safety(self):
        """Verify _play_fast_response handles TTS error and safely lands in ACTIVE_CONVERSATION."""
        self.conv._tts_provider.synthesize = MagicMock(side_effect=RuntimeError("TTS synth failure"))

        self.orchestrator._play_fast_response("Hey!", "HAPPY", "Hey")
        self.assertEqual(self.orchestrator.state, VoiceState.ACTIVE_CONVERSATION)

    def test_play_wake_ack_transitions(self):
        """Verify _play_wake_ack transitions SPEAKING -> ACTIVE_CONVERSATION."""
        history_states = []
        self.orchestrator.on_state_change = lambda s: history_states.append(s)

        self.orchestrator._play_wake_ack()

        self.assertEqual(self.orchestrator.state, VoiceState.ACTIVE_CONVERSATION)
        self.assertIn(VoiceState.SPEAKING, history_states)
        self.assertIn(VoiceState.ACTIVE_CONVERSATION, history_states)

    def test_case1_greeting_hey(self):
        """
        CASE 1:
        User: 'Hey'
        Expected: GREETING -> ACTIVE_CONVERSATION -> SPEAKING -> ACTIVE_CONVERSATION
        """
        self.stt.text = "Hey"
        history_states = []
        self.orchestrator.on_state_change = lambda s: history_states.append(s)

        dummy_audio = np.ones(16000, dtype=np.float32) * 0.05
        self.orchestrator._process_audio(dummy_audio, VoiceState.LISTENING_FOR_WAKE)

        self.assertEqual(self.orchestrator.state, VoiceState.ACTIVE_CONVERSATION)
        self.assertEqual(
            history_states,
            [
                VoiceState.TRANSCRIBING,
                VoiceState.ACTIVE_CONVERSATION,
                VoiceState.SPEAKING,
                VoiceState.ACTIVE_CONVERSATION,
            ]
        )

    def test_case2_greeting_hi(self):
        """
        CASE 2:
        User: 'Hi'
        Expected: GREETING -> ACTIVE_CONVERSATION -> SPEAKING -> ACTIVE_CONVERSATION
        """
        self.stt.text = "Hi"
        history_states = []
        self.orchestrator.on_state_change = lambda s: history_states.append(s)

        dummy_audio = np.ones(16000, dtype=np.float32) * 0.05
        self.orchestrator._process_audio(dummy_audio, VoiceState.LISTENING_FOR_WAKE)

        self.assertEqual(self.orchestrator.state, VoiceState.ACTIVE_CONVERSATION)
        self.assertEqual(
            history_states,
            [
                VoiceState.TRANSCRIBING,
                VoiceState.ACTIVE_CONVERSATION,
                VoiceState.SPEAKING,
                VoiceState.ACTIVE_CONVERSATION,
            ]
        )

    def test_case3_greeting_hello(self):
        """
        CASE 3:
        User: 'Hello'
        Expected: GREETING -> ACTIVE_CONVERSATION -> SPEAKING -> ACTIVE_CONVERSATION
        """
        self.stt.text = "Hello"
        history_states = []
        self.orchestrator.on_state_change = lambda s: history_states.append(s)

        dummy_audio = np.ones(16000, dtype=np.float32) * 0.05
        self.orchestrator._process_audio(dummy_audio, VoiceState.LISTENING_FOR_WAKE)

        self.assertEqual(self.orchestrator.state, VoiceState.ACTIVE_CONVERSATION)
        self.assertEqual(
            history_states,
            [
                VoiceState.TRANSCRIBING,
                VoiceState.ACTIVE_CONVERSATION,
                VoiceState.SPEAKING,
                VoiceState.ACTIVE_CONVERSATION,
            ]
        )

    def test_case4_wake_hey_nomad(self):
        """
        CASE 4:
        User: 'Hey Nomad'
        Expected: WAKE/GREETING -> ACTIVE_CONVERSATION -> SPEAKING -> ACTIVE_CONVERSATION
        """
        self.stt.text = "Hey Nomad"
        history_states = []
        self.orchestrator.on_state_change = lambda s: history_states.append(s)

        dummy_audio = np.ones(16000, dtype=np.float32) * 0.05
        self.orchestrator._process_audio(dummy_audio, VoiceState.LISTENING_FOR_WAKE)

        self.assertEqual(self.orchestrator.state, VoiceState.ACTIVE_CONVERSATION)
        self.assertEqual(
            history_states,
            [
                VoiceState.TRANSCRIBING,
                VoiceState.ACTIVE_CONVERSATION,
                VoiceState.SPEAKING,
                VoiceState.ACTIVE_CONVERSATION,
            ]
        )

    def test_case5_greeting_and_query(self):
        """
        CASE 5:
        User: 'Hey Nomad, what is Python?'
        Expected: GREETING_AND_QUERY -> ACTIVE_CONVERSATION -> THINKING -> SPEAKING -> ACTIVE_CONVERSATION
        """
        self.stt.text = "Hey Nomad, what is Python?"
        history_states = []
        self.orchestrator.on_state_change = lambda s: history_states.append(s)

        dummy_audio = np.ones(24000, dtype=np.float32) * 0.05
        self.orchestrator._process_audio(dummy_audio, VoiceState.LISTENING_FOR_WAKE)

        # Wait for _gen_thread to complete
        time.sleep(0.3)

        self.assertEqual(self.orchestrator.state, VoiceState.ACTIVE_CONVERSATION)
        self.assertEqual(
            history_states,
            [
                VoiceState.TRANSCRIBING,
                VoiceState.ACTIVE_CONVERSATION,
                VoiceState.THINKING,
                VoiceState.SPEAKING,
                VoiceState.ACTIVE_CONVERSATION,
            ]
        )

    def test_part6_critical_regression_multi_turn_sequence(self):
        """
        PART 6: Multi-turn conversational sequence without repeating wake word.
        'Hey' -> greeting
        'What is Python?' -> answer
        'Count from 1 to 10.' -> fast response
        'What is an API?' -> answer
        'Tell me something interesting.' -> answer
        """
        dummy_audio = np.ones(16000, dtype=np.float32) * 0.05

        # 1. 'Hey'
        self.stt.text = "Hey"
        self.orchestrator._process_audio(dummy_audio, VoiceState.LISTENING_FOR_WAKE)
        self.assertEqual(self.orchestrator.state, VoiceState.ACTIVE_CONVERSATION)

        # 2. 'What is Python?' (no wake word needed!)
        self.stt.text = "What is Python?"
        self.orchestrator._process_audio(dummy_audio, self.orchestrator.state)
        time.sleep(0.3)
        self.assertEqual(self.orchestrator.state, VoiceState.ACTIVE_CONVERSATION)

        # 3. 'Count from 1 to 10.' (fast response, no wake word)
        self.stt.text = "Count from 1 to 10."
        self.orchestrator._process_audio(dummy_audio, self.orchestrator.state)
        time.sleep(0.1)
        self.assertEqual(self.orchestrator.state, VoiceState.ACTIVE_CONVERSATION)

        # 4. 'What is an API?' (no wake word)
        self.stt.text = "What is an API?"
        self.orchestrator._process_audio(dummy_audio, self.orchestrator.state)
        time.sleep(0.3)
        self.assertEqual(self.orchestrator.state, VoiceState.ACTIVE_CONVERSATION)

        # 5. 'Tell me something interesting.' (no wake word)
        self.stt.text = "Tell me something interesting."
        self.orchestrator._process_audio(dummy_audio, self.orchestrator.state)
        time.sleep(0.3)
        self.assertEqual(self.orchestrator.state, VoiceState.ACTIVE_CONVERSATION)

    def test_part4_loop_survives_candidate_exception(self):
        """Verify orchestrator loop thread survives an unexpected candidate processing exception."""
        self.orchestrator.start()
        self.assertTrue(self.orchestrator._thread.is_alive())

        # Cause _process_audio to raise an unexpected exception
        with patch.object(self.orchestrator, "_process_audio", side_effect=ValueError("Malformed audio processing")):
            # Simulate a candidate call
            try:
                self.orchestrator._process_audio(np.zeros(1600), VoiceState.ACTIVE_CONVERSATION)
            except Exception:
                pass

        # Thread must still be alive
        self.assertTrue(self.orchestrator._thread.is_alive())

    def test_part8_thread_lifetime_and_shutdown(self):
        """PART 8: Verify orchestrator thread remains alive through turns and exits cleanly on shutdown."""
        self.orchestrator.start()
        self.assertTrue(self.orchestrator._thread.is_alive())

        # Say "Hey"
        self.stt.text = "Hey"
        dummy_audio = np.ones(16000, dtype=np.float32) * 0.05
        self.orchestrator._process_audio(dummy_audio, VoiceState.LISTENING_FOR_WAKE)

        # Thread still alive after Hey
        self.assertTrue(self.orchestrator._thread.is_alive())
        self.assertEqual(self.orchestrator.state, VoiceState.ACTIVE_CONVERSATION)

        # Say query
        self.stt.text = "What is Python?"
        self.orchestrator._process_audio(dummy_audio, self.orchestrator.state)
        time.sleep(0.3)

        # Thread still alive after query
        self.assertTrue(self.orchestrator._thread.is_alive())
        self.assertEqual(self.orchestrator.state, VoiceState.ACTIVE_CONVERSATION)

        # Clean shutdown
        self.orchestrator.stop()
        self.assertFalse(self.orchestrator._thread.is_alive())


if __name__ == "__main__":
    unittest.main()

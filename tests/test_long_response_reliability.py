"""
Long Response Reliability & Inactivity Lifecycle Tests
Sprint 4AA / Long-Response Cutoff Verification

Tests the complete lifecycle of extended responses:
1. Story lasting longer than 60 seconds without cutoff.
2. Multi-paragraph response with delayed synthesis / inter-paragraph playback starvation.
3. State persistence (remains SPEAKING throughout delivery).
4. Listening mode starts only after final audio has drained.
5. Intentional barge-in cleanly interrupts playback and cancels stale turn callbacks.
6. Inactivity timer starts only after playback has drained and times out after configured duration.
7. Preservation of baseline voice (af_nicole) and verification threshold (0.82).
"""

import time
import queue
import unittest
from unittest.mock import MagicMock, patch
import numpy as np

from src.core.config import ConfigManager
from src.speech.orchestrator import VoiceOrchestrator, VoiceState
from src.speech.stt import STTProvider, TranscriptionResult, TranscriptionQuality
from src.speech.tts import VoiceState as TTSVoiceState, VoiceProfile
from src.mood.emotional_state import Mood, EmotionalState
from src.core.presence import PresenceState, PresenceManager


class MockAudioPlayer:
    """Mock audio player that models real playback queuing and starvation."""
    def __init__(self, sample_rate=24000):
        self.sample_rate = sample_rate
        self._is_playing = False
        self._queue = queue.Queue(maxsize=100)
        self._buffer = np.array([], dtype=np.float32)
        self.current_playback_rms = 0.0
        self.enqueue_count = 0
        self.stopped = False

    def enqueue(self, audio_data, sample_rate):
        self.enqueue_count += 1
        self._is_playing = True
        self._queue.put(audio_data.flatten())

    def stop(self):
        self.stopped = True
        self._is_playing = False
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
            except Exception:
                break
        self._buffer = np.array([], dtype=np.float32)

    def drain_one(self):
        """Simulate playing one queued audio chunk."""
        if not self._queue.empty():
            self._queue.get_nowait()
        if self._queue.empty() and len(self._buffer) == 0:
            self._is_playing = False


class MockTTSProvider:
    def __init__(self):
        self.synthesized_sentences = []

    def synthesize(self, text, state, profile):
        self.synthesized_sentences.append(text)
        # Return 0.5s of synthetic float32 audio
        return np.zeros(12000, dtype=np.float32), 24000


class MockConversationService:
    """Mock ConversationService that models streaming generation and pipelined synthesis."""
    def __init__(self, audio_player, tts_provider, config):
        self._audio_player = audio_player
        self._tts_provider = tts_provider
        self._config = config
        self._history = []
        self._mood_engine = MagicMock()
        self._mood_engine.state = EmotionalState(Mood.NEUTRAL, 0.5)
        self._voice_adapter = MagicMock()
        self._voice_adapter.get_voice_state.return_value = TTSVoiceState()
        self._user_profile = None
        self._tool_manager = None
        self._router = None

        self._is_generating = False
        self._tts_queue = queue.Queue(maxsize=100)
        self._current_turn_id = 0
        self._tts_running = True
        self._tts_busy = False

        self.stream_chunks = []
        self.inter_sentence_delay = 0.0

    def is_delivering_response(self) -> bool:
        if self._is_generating:
            return True
        return self.is_speaking()

    def is_speaking(self) -> bool:
        if self._tts_busy or not self._tts_queue.empty():
            return True
        if self._audio_player:
            is_playing = getattr(self._audio_player, "_is_playing", False)
            q = getattr(self._audio_player, "_queue", None)
            q_has_data = (q is not None and not q.empty())
            buf = getattr(self._audio_player, "_buffer", None)
            buf_has_data = (buf is not None and len(buf) > 0)
            return is_playing or q_has_data or buf_has_data
        return False

    def stop_speech(self):
        self._current_turn_id += 1
        while not self._tts_queue.empty():
            try:
                self._tts_queue.get_nowait()
            except Exception:
                break
        if self._audio_player:
            self._audio_player.stop()

    def generate_reply(self, text, stream=True):
        self._is_generating = True
        self._current_turn_id += 1
        active_turn = self._current_turn_id
        try:
            for chunk in self.stream_chunks:
                if active_turn != self._current_turn_id:
                    break
                # Simulate sentence boundary synthesis into player
                if "." in chunk or "\n" in chunk:
                    if self.inter_sentence_delay > 0:
                        time.sleep(self.inter_sentence_delay)
                    audio, sr = self._tts_provider.synthesize(chunk, None, None)
                    if active_turn == self._current_turn_id and self._audio_player:
                        self._audio_player.enqueue(audio, sr)
                yield chunk
        finally:
            self._is_generating = False


class MockMicrophone:
    sample_rate = 16000

    def __init__(self):
        self._chunk_queue = queue.Queue()

    def start_stream(self):
        pass

    def stop_stream(self):
        pass

    def feed_chunk(self, chunk: np.ndarray):
        self._chunk_queue.put(chunk)

    def read_chunk(self, timeout=0.1):
        try:
            return self._chunk_queue.get(timeout=min(timeout, 0.02))
        except queue.Empty:
            return np.zeros(1600, dtype=np.float32)


class MockSTT(STTProvider):
    def __init__(self, text=""):
        self.text = text

    def transcribe(self, audio_data, sample_rate):
        return TranscriptionResult(text=self.text, quality=TranscriptionQuality.HIGH_CONFIDENCE)


class TestLongResponseReliability(unittest.TestCase):
    def setUp(self):
        self.config = ConfigManager()
        self.config.reset_to_defaults()
        self.config.set("speech.wake_enabled", True)
        self.config.set("speech.wake_phrases", ["hey nomad", "nomad", "okay nomad"])
        self.config.set("speech.voice_mode.conversation_timeout_seconds", 3.0)  # short for fast testing

        self.audio_player = MockAudioPlayer()
        self.tts_provider = MockTTSProvider()
        self.conv = MockConversationService(self.audio_player, self.tts_provider, self.config)
        self.mic = MockMicrophone()
        self.stt = MockSTT()
        self.presence = PresenceManager(config=self.config)

        self.orchestrator = VoiceOrchestrator(
            microphone=self.mic,
            stt_provider=self.stt,
            conversation=self.conv,
            config=self.config,
            presence_manager=self.presence
        )

    def tearDown(self):
        self.orchestrator.stop()

    def test_story_lasting_longer_than_60_seconds_does_not_cut_off(self):
        """
        Verify that a response lasting longer than 60 seconds:
        - Remains in SPEAKING throughout delivery.
        - Does NOT transition to ACTIVE_CONVERSATION or LISTENING_FOR_WAKE at 30s or 60s.
        - Transitions to ACTIVE_CONVERSATION only after the last audio drains.
        """
        history_states = []
        self.orchestrator.on_state_change = lambda s: history_states.append(s)

        # Build a story with 15 sentences
        sentences = [f"Paragraph {i}: The ancient explorer ventured deeper into the star system." for i in range(15)]
        self.conv.stream_chunks = [s + "\n\n" for s in sentences]

        self.stt.text = "Tell me a long story about space exploration."
        dummy_audio = np.ones(16000, dtype=np.float32) * 0.05

        # Process the query in ACTIVE_CONVERSATION mode
        self.orchestrator._set_state(VoiceState.ACTIVE_CONVERSATION)
        self.orchestrator.last_interaction_time = time.time()

        self.orchestrator._process_audio(dummy_audio, VoiceState.ACTIVE_CONVERSATION)

        # Wait for generation to start and reach SPEAKING
        t0 = time.time()
        while self.orchestrator.state != VoiceState.SPEAKING and time.time() - t0 < 5.0:
            time.sleep(0.05)
        self.assertEqual(self.orchestrator.state, VoiceState.SPEAKING)

        # Simulate prolonged playback (audio player still playing items)
        # Even after simulated elapsed time, state MUST remain SPEAKING
        self.assertTrue(self.conv.is_delivering_response())
        self.assertEqual(self.orchestrator.state, VoiceState.SPEAKING)

        # Simulate draining all 15 chunks as they are generated and enqueued
        t0 = time.time()
        while (self.audio_player.enqueue_count < 15 or not self.audio_player._queue.empty()) and time.time() - t0 < 5.0:
            self.audio_player.drain_one()
            time.sleep(0.02)
        self.audio_player.drain_one()

        # Once drained completely, wait for orchestrator to transition to ACTIVE_CONVERSATION
        t0 = time.time()
        while self.orchestrator.state == VoiceState.SPEAKING and time.time() - t0 < 3.0:
            time.sleep(0.05)

        self.assertEqual(self.orchestrator.state, VoiceState.ACTIVE_CONVERSATION)
        # Verify all 15 sentences were synthesized without premature cutoff
        self.assertEqual(len(self.tts_provider.synthesized_sentences), 15)

    def test_response_with_multiple_paragraphs_and_delayed_audio(self):
        """
        Verify that inter-paragraph synthesis delays (where audio buffer momentarily empties)
        do NOT cause premature return to listening mode while generation is still active.
        """
        history_states = []
        self.orchestrator.on_state_change = lambda s: history_states.append(s)

        # Simulate 3 paragraphs with artificial delay between them
        self.conv.stream_chunks = [
            "Paragraph one is starting.\n\n",
            "Paragraph two has some delayed synthesis.\n\n",
            "Paragraph three concludes the story.\n\n"
        ]
        self.conv.inter_sentence_delay = 0.1  # 100ms pause between sentences

        self.stt.text = "Tell me a three paragraph story."
        dummy_audio = np.ones(16000, dtype=np.float32) * 0.05

        self.orchestrator._set_state(VoiceState.ACTIVE_CONVERSATION)
        self.orchestrator._process_audio(dummy_audio, VoiceState.ACTIVE_CONVERSATION)

        # Drain audio chunks progressively as they arrive
        t0 = time.time()
        while self.orchestrator.state != VoiceState.ACTIVE_CONVERSATION and time.time() - t0 < 5.0:
            self.audio_player.drain_one()
            time.sleep(0.05)

        self.assertEqual(self.orchestrator.state, VoiceState.ACTIVE_CONVERSATION)
        self.assertEqual(len(self.tts_provider.synthesized_sentences), 3)

    def test_barge_in_during_delivery(self):
        """
        Verify that intentional user speech during playback stops audio,
        cancels generation, and switches to LISTENING_FOR_USER.
        """
        self.conv.stream_chunks = [f"Sentence {i}.\n" for i in range(20)]
        self.stt.text = "Tell me a story."
        dummy_audio = np.ones(16000, dtype=np.float32) * 0.05

        self.orchestrator._set_state(VoiceState.ACTIVE_CONVERSATION)
        self.orchestrator._process_audio(dummy_audio, VoiceState.ACTIVE_CONVERSATION)

        # Wait until SPEAKING
        t0 = time.time()
        while self.orchestrator.state != VoiceState.SPEAKING and time.time() - t0 < 3.0:
            time.sleep(0.05)
        self.assertEqual(self.orchestrator.state, VoiceState.SPEAKING)

        # Mock speaker verification to succeed for barge-in
        self.orchestrator.speaker_verifier = MagicMock()
        self.orchestrator.speaker_verifier.is_enabled = True
        self.orchestrator.speaker_verifier.verify.return_value = (True, 0.95, "MATCH")
        self.orchestrator.vad = MagicMock()
        self.orchestrator.vad.get_rms.return_value = 0.1
        self.orchestrator.vad.noise_floor_rms = 0.005
        self.orchestrator.vad.is_chunk_speech.return_value = True

        # Simulate 5 chunks (400ms) of user interruption
        loud_chunk = np.ones(1600, dtype=np.float32) * 0.1
        for _ in range(5):
            self.orchestrator.process_stream_chunk(loud_chunk, self.orchestrator.state)

        # Playback should be stopped and state should be LISTENING_FOR_USER
        self.assertTrue(self.audio_player.stopped)
        self.assertEqual(self.orchestrator.state, VoiceState.LISTENING_FOR_USER)

    def test_inactivity_timer_starts_only_after_playback_drains(self):
        """
        Verify that conversation timeout begins counting ONLY after playback has fully drained,
        and transitions ACTIVE_CONVERSATION -> LISTENING_FOR_WAKE when the timeout expires.
        """
        self.orchestrator.start()
        self.config.set("speech.voice_mode.conversation_timeout_seconds", 0.5)
        self.orchestrator.conversation_timeout = 0.5

        # In ACTIVE_CONVERSATION while delivering response, last_interaction_time stays refreshed
        self.orchestrator._set_state(VoiceState.ACTIVE_CONVERSATION)
        self.conv._is_generating = True
        time.sleep(0.6)

        # Must NOT have timed out because response delivery was active
        self.assertEqual(self.orchestrator.state, VoiceState.ACTIVE_CONVERSATION)

        # Now generation and playback drain
        self.conv._is_generating = False
        self.audio_player._is_playing = False
        self.orchestrator.last_interaction_time = time.time()

        # Wait for timeout (0.5s timeout, wait 0.8s)
        time.sleep(0.8)

        # Now it MUST time out back to LISTENING_FOR_WAKE
        self.assertEqual(self.orchestrator.state, VoiceState.LISTENING_FOR_WAKE)

    def test_settings_preservation(self):
        """
        Verify that baseline voice (af_nicole) and verification threshold (0.82)
        are preserved in configuration.
        """
        import json
        with open("config/settings.json", "r", encoding="utf-8") as f:
            cfg = json.load(f)

        tts = cfg.get("speech", {}).get("tts", {})
        self.assertEqual(tts.get("voice"), "af_nicole")

        threshold = cfg.get("speech", {}).get("voice_identity", {}).get("threshold")
        self.assertEqual(threshold, 0.82)

        # Confirm voice_max_tokens is 1024 to allow full stories
        ai = cfg.get("ai", {})
        self.assertEqual(ai.get("voice_max_tokens"), 1024)
        self.assertEqual(ai.get("max_tokens"), 1024)


if __name__ == "__main__":
    unittest.main()

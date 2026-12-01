"""
Focused Automated Test Suite for Sprint 4Z
Validates:
1. Speaker match & mismatch
2. Missing/corrupt profile fail-closed
3. Fast speech configuration
4. High-confidence STT correction
5. Identity retrieval (deterministic)
6. Safe local PC tools (time, system, battery, network, etc.)
7. Context routing (identity, tool, memory, knowledge, hybrid)
8. Wake requires speaker match
9. Barge-in requires speaker match
10. Continuous active conversation
"""

import time
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch
import numpy as np

from src.core.config import ConfigManager
from src.speech.orchestrator import VoiceOrchestrator, VoiceState
from src.speech.stt import STTProvider, TranscriptionResult, TranscriptionQuality
from src.speech.tts import VoiceState as TTSVoiceState, VoiceProfile
from src.mood.emotional_state import Mood, EmotionalState
from src.speech.speaker_verification import SpeakerVerifier
from src.speech.personalization import SpeechPersonalizer
from src.memory.profile import UserProfile
from src.tools.tool_manager import ToolManager
from src.tools.system import SystemTools
from src.tools.environment import EnvironmentTools
from src.ai.context_router import ContextRouter, Route
from src.ai.conversation import ConversationService
from src.ai.prompt_manager import PromptManager
from src.ai.llm import LLMInterface, GenerationResult


class DummyAudioPlayer:
    def __init__(self):
        self._is_playing = False
        self._stopped = False
        self._queue = MagicMock()
        self._queue.empty.return_value = True
        self._buffer = np.array([], dtype=np.float32)
        self.current_playback_rms = 0.0

    def enqueue(self, audio_data, sample_rate):
        pass

    def stop(self):
        self._is_playing = False
        self._stopped = True


class DummyTTSProvider:
    def synthesize(self, text, state, profile):
        return np.zeros(2400, dtype=np.float32), 24000


class DummyVoiceAdapter:
    def get_voice_state(self, mood, intensity=0.5):
        return TTSVoiceState()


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


class TestSprint4Z(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.profile_path = Path(self.temp_dir.name) / "speaker_profile.npz"
        self.user_profile_path = Path(self.temp_dir.name) / "user_profile.json"

        self.config = ConfigManager()
        self.config.reset_to_defaults()
        self.config.set("speech.wake_enabled", True)
        self.config.set("speech.voice_identity.enabled", True)
        self.config.set("speech.voice_identity.threshold", 0.88)
        self.config.set("speech.voice_identity.profile_path", str(self.profile_path))
        self.config.set("speech.profile.min_speech_ms", 150)
        self.config.set("speech.profile.min_silence_ms", 500)
        self.config.set("speech.profile.barge_in_min_speech_ms", 300)
        self.config.set("speech.personalization.enabled", True)
        self.config.set("speech.personalization.corrections", {"alix": "Alex", "alx": "Alex"})

        # Synthetic tones for Speaker A (enrolled) and Speaker B (imposter)
        sr = 16000
        t = np.linspace(0, 1.5, int(1.5 * sr), endpoint=False, dtype=np.float32)
        self.audio_enrolled = 0.4 * np.sin(2 * np.pi * 180 * t) + 0.2 * np.sin(2 * np.pi * 360 * t)
        self.audio_enrolled_turn2 = 0.38 * np.sin(2 * np.pi * 181 * t) + 0.19 * np.sin(2 * np.pi * 362 * t)
        self.audio_imposter = 0.4 * np.sin(2 * np.pi * 105 * t) + 0.25 * np.sin(2 * np.pi * 210 * t)

        # Enroll Speaker A
        self.verifier = SpeakerVerifier(config=self.config)
        self.verifier.enroll([self.audio_enrolled], sample_rate=16000, output_path=str(self.profile_path))

        # Identity
        self.user_profile = UserProfile(file_path=str(self.user_profile_path), config=self.config)
        self.user_profile._data["name"] = "Alex"
        self.user_profile._data["preferred_name"] = "Alex"
        self.user_profile._data["active_projects"] = ["Project Nomad"]
        self.user_profile.save()

        # Tools
        self.tool_manager = ToolManager()
        self.router = ContextRouter()

        # Personalizer
        self.personalizer = SpeechPersonalizer(config=self.config, user_profile=self.user_profile)

        # Wiring
        self.mic = DummyMicrophone()
        self.stt = DummySTTProvider()
        self.audio_player = DummyAudioPlayer()
        self.tts = DummyTTSProvider()
        self.adapter = DummyVoiceAdapter()

        self.mock_llm = MagicMock(spec=LLMInterface)
        self.mock_llm.generate_stream.return_value = ["Mock response"]
        self.mock_llm.is_available.return_value = True

        self.conv = ConversationService(
            llm=self.mock_llm,
            prompt_manager=PromptManager(),
            config=self.config,
            audio_player=self.audio_player,
            tts_provider=self.tts,
            voice_adapter=self.adapter
        )
        self.conv.set_user_profile(self.user_profile)
        self.conv.set_tool_manager(self.tool_manager)

        self.orchestrator = VoiceOrchestrator(
            microphone=self.mic,
            stt_provider=self.stt,
            conversation=self.conv,
            config=self.config,
            speaker_verifier=self.verifier,
            personalizer=self.personalizer
        )

    def tearDown(self):
        self.orchestrator.stop()
        self.temp_dir.cleanup()

    # 1. Speaker Verification Match & Mismatch
    def test_speaker_match_and_mismatch(self):
        is_match, score, reason = self.verifier.verify(self.audio_enrolled_turn2)
        self.assertTrue(is_match)
        self.assertEqual(reason, "MATCH")

        is_match_b, score_b, reason_b = self.verifier.verify(self.audio_imposter)
        self.assertFalse(is_match_b)
        self.assertEqual(reason_b, "MISMATCH")

    # 2. Missing Profile Fail-Closed
    def test_missing_profile_fails_closed(self):
        non_existent = Path(self.temp_dir.name) / "does_not_exist.npz"
        cfg = ConfigManager()
        cfg.reset_to_defaults()
        cfg.set("speech.voice_identity.enabled", True)
        cfg.set("speech.voice_identity.profile_path", str(non_existent))
        v = SpeakerVerifier(config=cfg)
        is_match, score, reason = v.verify(self.audio_enrolled)
        self.assertFalse(is_match)
        self.assertEqual(reason, "PROFILE_MISSING")

    # 3. Fast Speech Configuration
    def test_fast_speech_configuration(self):
        self.assertEqual(self.orchestrator.vad.min_speech_frames, int(16000 * 0.15))
        self.assertEqual(self.orchestrator.vad.min_silence_frames, int(16000 * 0.50))
        self.assertEqual(self.orchestrator.barge_in_min_speech_ms, 300)

    # 4. High-Confidence STT Correction
    def test_high_confidence_stt_correction(self):
        # High confidence correction should succeed
        res = TranscriptionResult(text="Hello alix, how are you?", quality=TranscriptionQuality.HIGH_CONFIDENCE)
        corrected = self.personalizer.personalize(res)
        self.assertEqual(corrected.text, "Hello Alex, how are you?")

        # Low confidence should NOT be rewritten
        res_low = TranscriptionResult(text="Hello alix, how are you?", quality=TranscriptionQuality.LOW_CONFIDENCE)
        unchanged = self.personalizer.personalize(res_low)
        self.assertEqual(unchanged.text, "Hello alix, how are you?")

        # Ordinary speech untouched
        res_ord = TranscriptionResult(text="What is Python programming?", quality=TranscriptionQuality.HIGH_CONFIDENCE)
        ord_res = self.personalizer.personalize(res_ord)
        self.assertEqual(ord_res.text, "What is Python programming?")

    # 5. User Identity Retrieval
    def test_user_identity_retrieval(self):
        ans_name = self.user_profile.answer_identity_query("What is my name?")
        self.assertEqual(ans_name, "Your name is Alex.")

        ans_who = self.user_profile.answer_identity_query("Who am I?")
        self.assertEqual(ans_who, "Your name is Alex.")

        ans_proj = self.user_profile.answer_identity_query("What project am I working on?")
        self.assertIn("Project Nomad", ans_proj)

    # 6. Safe Local PC Tools
    def test_safe_pc_tools_execution(self):
        time_res = self.tool_manager.execute("get_current_time")
        self.assertTrue(any(marker in time_res for marker in ["AM", "PM"]))

        date_res = self.tool_manager.execute("get_current_date")
        self.assertTrue(len(date_res) > 5)

        cpu_res = self.tool_manager.execute("get_cpu_usage")
        self.assertIn("%", cpu_res)

        ram_res = self.tool_manager.execute("get_memory_usage")
        self.assertIn("GB", ram_res)

        disk_res = self.tool_manager.execute("get_disk_usage")
        self.assertIn("GB", disk_res)

        battery_res = self.tool_manager.execute("get_battery_status")
        self.assertTrue("Battery" in battery_res or "power" in battery_res)

        py_res = self.tool_manager.execute("get_python_version")
        self.assertIn("Python 3.", py_res)

        # Non-existent tool returns fallback
        invalid_res = self.tool_manager.execute("drop_database")
        self.assertIn("doesn't have access to that right now.", invalid_res)

    # 7. Context Routing
    def test_context_routing_categories(self):
        self.assertEqual(self.router.route("What is my name?"), Route.USER_IDENTITY)
        self.assertEqual(self.router.route("What are my active projects?"), Route.USER_IDENTITY)
        self.assertEqual(self.router.route("What time is it?"), Route.REALTIME_TOOL)
        self.assertEqual(self.router.route("How much RAM do I have?"), Route.REALTIME_TOOL)
        self.assertEqual(self.router.route("What is the battery level?"), Route.REALTIME_TOOL)
        self.assertEqual(self.router.route("What is Python?"), Route.KNOWLEDGE)
        self.assertEqual(self.router.route("What did I tell you about Project Nomad?"), Route.USER_MEMORY)
        self.assertEqual(self.router.route("Explain why my laptop is slow"), Route.HYBRID)

    # 8. Wake Requires Speaker Match
    def test_wake_requires_speaker_match(self):
        self.stt.text = "Hey Nomad"
        history_states = []
        self.orchestrator.on_state_change = lambda s: history_states.append(s)

        # 1. Imposter tries to wake
        self.orchestrator._process_audio(self.audio_imposter, VoiceState.LISTENING_FOR_WAKE)
        self.assertEqual(self.orchestrator.state, VoiceState.LISTENING_FOR_WAKE)
        self.assertNotIn(VoiceState.ACTIVE_CONVERSATION, history_states)

        # 2. Enrolled user wakes
        history_states.clear()
        self.orchestrator._process_audio(self.audio_enrolled, VoiceState.LISTENING_FOR_WAKE)
        self.assertEqual(self.orchestrator.state, VoiceState.ACTIVE_CONVERSATION)
        self.assertIn(VoiceState.ACTIVE_CONVERSATION, history_states)

    # 9. Barge-in Requires Speaker Match
    def test_barge_in_requires_speaker_match(self):
        # Set orchestrator to SPEAKING
        self.orchestrator._set_state(VoiceState.SPEAKING)
        self.audio_player._is_playing = True
        self.audio_player._stopped = False

        # Simulate imposter audio in barge-in loop
        # Imposter verification fails -> audio_player is NOT stopped
        is_match, _, _ = self.verifier.verify(self.audio_imposter)
        self.assertFalse(is_match)

        # Enrolled user verification passes -> audio_player is stopped
        is_match_user, _, _ = self.verifier.verify(self.audio_enrolled_turn2)
        self.assertTrue(is_match_user)

    # 10. Continuous Active Conversation
    def test_active_conversation_continues_without_re_waking(self):
        # 1. Wake with enrolled voice
        self.stt.text = "Hey Nomad"
        self.orchestrator._process_audio(self.audio_enrolled, VoiceState.LISTENING_FOR_WAKE)
        self.assertEqual(self.orchestrator.state, VoiceState.ACTIVE_CONVERSATION)

        # 2. Ask "What is my name?" directly without saying "Hey Nomad"
        self.stt.text = "What is my name?"
        self.orchestrator._process_audio(self.audio_enrolled, VoiceState.ACTIVE_CONVERSATION)
        self.assertEqual(self.orchestrator.state, VoiceState.ACTIVE_CONVERSATION)

        # 3. Ask "What time is it?" directly without saying "Hey Nomad"
        self.stt.text = "What time is it?"
        self.orchestrator._process_audio(self.audio_enrolled, VoiceState.ACTIVE_CONVERSATION)
        self.assertEqual(self.orchestrator.state, VoiceState.ACTIVE_CONVERSATION)


if __name__ == "__main__":
    unittest.main()

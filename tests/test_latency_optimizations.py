"""
Unit tests for CPU Latency Optimization & Time-to-First-Audio (Project Nomad).

Covers:
1. First-chunk clause-boundary streaming and chunk 2+ sentence-only prosody.
2. Static system-prompt KV-cache prefix stability across varied per-turn contexts.
3. Adaptive short-utterance VAD silence tolerance (~1200ms short vs 2000ms+ long).
4. Per-turn latency telemetry populated in ConversationService.last_turn_metrics.

All tests mock LLM/TTS/audio calls and run 100% offline-safe and deterministically.
"""

import queue
import time
import unittest
from unittest.mock import MagicMock, patch
import numpy as np

from src.ai.conversation import ConversationService
from src.ai.llm import LLMInterface, LLMProvider, GenerationOptions, GenerationResult
from src.ai.personality import PersonalityLoader
from src.ai.prompt_manager import PromptManager
from src.core.config import ConfigManager
from src.mood.emotional_state import EmotionalState, Mood
from src.speech.orchestrator import VoiceOrchestrator, VoiceState, UtteranceState
from src.speech.stt import STTProvider, TranscriptionResult, TranscriptionQuality
from src.speech.tts import KokoroProvider, VoiceAdapter, VoiceProfile, VoiceState as TTSVoiceState
from src.speech.vad import VAD


class ChunkedMockLLM(LLMProvider):
    def __init__(self, chunks=None, delay_per_chunk=0.0):
        self.chunks = chunks or ["Hello there!"]
        self.delay_per_chunk = delay_per_chunk
        self.calls = []

    def is_available(self) -> bool:
        return True

    def generate(self, prompt: str, system_prompt: str = "", options=None, priority=None) -> GenerationResult:
        self.calls.append({"prompt": prompt, "system_prompt": system_prompt, "options": options})
        return GenerationResult(text="".join(self.chunks), success=True, tokens_generated=len(self.chunks), provider="mock")

    def generate_stream(self, prompt: str, system_prompt: str = "", options=None):
        self.calls.append({"prompt": prompt, "system_prompt": system_prompt, "options": options})
        for c in self.chunks:
            if self.delay_per_chunk > 0:
                time.sleep(self.delay_per_chunk)
            yield c

    def shutdown(self):
        pass


class DummyAudioPlayer:
    def __init__(self):
        self._is_playing = False
        self._queue = queue.Queue(maxsize=50)
        self._buffer = np.array([], dtype=np.float32)
        self.current_playback_rms = 0.0
        self.enqueued = []
        self.stop_calls = 0

    def enqueue(self, audio_data, sample_rate):
        self.enqueued.append((audio_data, sample_rate))
        self._is_playing = True

    def stop(self):
        self.stop_calls += 1
        self._is_playing = False


class DummyMicrophone:
    sample_rate = 16000

    def start_stream(self):
        pass

    def stop_stream(self):
        pass

    def read_chunk(self, timeout=0.1):
        return np.zeros(1600, dtype=np.float32)


class DummySTT(STTProvider):
    def transcribe(self, audio_data, sample_rate):
        return TranscriptionResult(text="test", quality=TranscriptionQuality.HIGH_CONFIDENCE)


def make_chunk(is_speech: bool, sample_rate: int = 16000, chunk_ms: int = 100) -> np.ndarray:
    n_samples = int(sample_rate * (chunk_ms / 1000.0))
    if is_speech:
        t = np.linspace(0, chunk_ms / 1000.0, n_samples, endpoint=False)
        return (0.30 * np.sin(2 * np.pi * 350 * t)).astype(np.float32)
    return np.zeros(n_samples, dtype=np.float32)


class TestFirstChunkClauseStreaming(unittest.TestCase):
    def test_first_chunk_flushes_on_qualifying_clause_boundary(self):
        # >= 36 chars AND >= 6 words before comma
        text = "Well let me check that right away for you, and then we can dive into the details."
        idx = ConversationService._find_sentence_boundary(text, is_final=False, first_chunk=True)
        self.assertIsNotNone(idx)
        flushed = text[:idx].strip()
        self.assertEqual(flushed, "Well let me check that right away for you,")
        self.assertGreaterEqual(len(flushed), 36)
        self.assertGreaterEqual(len(flushed.split()), 6)

    def test_first_chunk_skips_short_opening_clause(self):
        # "Sure thing, " is only 11 chars & 2 words -> must NOT split on first comma
        text = "Sure thing, I found the exact Python release timeline for you, and here are the highlights."
        idx = ConversationService._find_sentence_boundary(text, is_final=False, first_chunk=True)
        self.assertIsNotNone(idx)
        flushed = text[:idx].strip()
        self.assertEqual(flushed, "Sure thing, I found the exact Python release timeline for you,")

    def test_first_chunk_ignores_decimals_abbreviations_and_hyphens(self):
        text = "Dr. Smith checked well-known Python 3.15 benchmarks yesterday, and the numbers looked very fast."
        idx = ConversationService._find_sentence_boundary(text, is_final=False, first_chunk=True)
        self.assertIsNotNone(idx)
        flushed = text[:idx].strip()
        # Must NOT split on "Dr.", "well-known", or "3.15"; splits cleanly after "yesterday,"
        self.assertEqual(flushed, "Dr. Smith checked well-known Python 3.15 benchmarks yesterday,")

        # Also check "e.g.," abbreviation is not split directly after comma
        eg_text = "There are many programming languages you could use today, e.g., Python is one of the best."
        idx_eg = ConversationService._find_sentence_boundary(eg_text, is_final=False, first_chunk=True)
        self.assertEqual(eg_text[:idx_eg].strip(), "There are many programming languages you could use today,")

    def test_full_sentence_preferred_when_sooner_than_clause(self):
        text = "Got it! Let me pull up those release notes for you right away, and check everything."
        idx = ConversationService._find_sentence_boundary(text, is_final=False, first_chunk=True)
        self.assertEqual(text[:idx].strip(), "Got it!")

    def test_chunk_two_onward_uses_sentence_only_boundaries(self):
        # Set up ConversationService with mocked TTS queueing so we inspect exact chunks queued
        cfg = ConfigManager()
        cfg.reset_to_defaults()
        cfg.set("speech.tts.enabled", True)
        cfg.set("memory.extraction.enabled", False)

        chunks = [
            "Well let me tell you something interesting right now, ",
            "because the stars are shining brightly tonight, ",
            "and the whole sky looks peaceful today. ",
            "Next paragraph has another long first clause here, ",
            "with plenty of words after it before ending."
        ]
        llm = LLMInterface(ChunkedMockLLM(chunks=chunks))
        conv = ConversationService(
            llm=llm,
            prompt_manager=PromptManager(),
            config=cfg,
            tts_provider=MagicMock(),
            audio_player=DummyAudioPlayer(),
            voice_adapter=VoiceAdapter(config=cfg),
        )
        queued_sentences = []
        with patch.object(conv, "_queue_sentence_synthesis", side_effect=lambda s, ctx, tid: queued_sentences.append(s.strip()) or True):
            list(conv.generate_reply("Tell me something interesting about space", stream=True))

        # Chunk #1 flushed early at the first qualifying comma:
        self.assertEqual(queued_sentences[0], "Well let me tell you something interesting right now,")
        # Chunk #2 waited past its comma until the period:
        self.assertEqual(
            queued_sentences[1],
            "because the stars are shining brightly tonight, and the whole sky looks peaceful today."
        )
        # Chunk #3 waited past its comma until the end of stream:
        self.assertEqual(
            queued_sentences[2],
            "Next paragraph has another long first clause here, with plenty of words after it before ending."
        )
        conv.shutdown()


class TestPromptPrefixStability(unittest.TestCase):
    def test_static_prefix_byte_identical_across_varied_contexts(self):
        loader = PersonalityLoader()
        nomad = loader.load("nomad")
        pm = PromptManager(system_instruction=loader.build_system_instruction(nomad))
        static_prefix = pm.get_static_prefix()

        prompt_turn_1 = pm.build_system_prompt({
            "memories": [{"fact_key": "hobby", "fact_value": "robotics"}],
            "mood": EmotionalState(mood=Mood.EXCITED, intensity=0.8),
        })
        prompt_turn_2 = pm.build_system_prompt({
            "tool_result": {"name": "get_cpu_usage", "output": "12%"},
            "mood": EmotionalState(mood=Mood.SHY, intensity=0.5),
        })

        self.assertTrue(prompt_turn_1.startswith(static_prefix))
        self.assertTrue(prompt_turn_2.startswith(static_prefix))

        # Dynamic sections appear strictly AFTER the static prefix
        tail_1 = prompt_turn_1[len(static_prefix):]
        tail_2 = prompt_turn_2[len(static_prefix):]
        self.assertIn("[USER MEMORY]", tail_1)
        self.assertIn("EXCITED", tail_1)
        self.assertIn("[REALTIME TOOL RESULT: get_cpu_usage]", tail_2)
        self.assertIn("SHY", tail_2)


class TestAdaptiveShortUtteranceVAD(unittest.TestCase):
    def test_vad_backward_compatible_defaults(self):
        vad = VAD()
        self.assertEqual(vad.sample_rate, 16000)
        self.assertTrue(vad.adaptive_short_utterance_enabled)
        self.assertEqual(vad.get_adaptive_silence_ms(900), 1200.0)
        self.assertEqual(vad.get_adaptive_silence_ms(2200), 2000.0)

    def test_orchestrator_short_utterance_finalizes_at_1200ms(self):
        cfg = ConfigManager()
        cfg.reset_to_defaults()
        cfg.set("speech.profile.min_speech_ms", 150)
        cfg.set("speech.vad.end_of_utterance_ms", 2000)
        cfg.set("speech.vad.end_of_utterance_min_ms", 2000)
        cfg.set("speech.vad.end_of_utterance_max_ms", 3000)
        cfg.set("speech.vad.adaptive_short_utterance_enabled", True)
        cfg.set("speech.vad.short_utterance_max_speech_ms", 1800)
        cfg.set("speech.vad.short_utterance_silence_ms", 1200)
        cfg.set("speech.voice_identity.enabled", False)

        orch = VoiceOrchestrator(
            microphone=DummyMicrophone(),
            stt_provider=DummySTT(),
            conversation=MagicMock(),
            config=cfg,
        )
        orch.state = VoiceState.ACTIVE_CONVERSATION

        # Feed 900ms crisp speech ("What time is it?") -> within [250ms, 1800ms]
        for _ in range(9):
            res = orch.process_stream_chunk(make_chunk(True), VoiceState.ACTIVE_CONVERSATION)
            self.assertIsNone(res)
        self.assertEqual(orch.utterance_state, UtteranceState.RECORDING)

        # Feed 1100ms silence -> not finalized yet
        for _ in range(11):
            res = orch.process_stream_chunk(make_chunk(False), VoiceState.ACTIVE_CONVERSATION)
            self.assertIsNone(res)
        self.assertEqual(orch.utterance_state, UtteranceState.POSSIBLE_END)

        # 12th silence chunk (1200ms) -> finalizes snappily!
        res_1200 = orch.process_stream_chunk(make_chunk(False), VoiceState.ACTIVE_CONVERSATION)
        self.assertIsNotNone(res_1200)
        self.assertEqual(orch.utterance_state, UtteranceState.IDLE)
        orch.stop()

    def test_orchestrator_longer_utterance_retains_full_2000ms_tolerance(self):
        cfg = ConfigManager()
        cfg.reset_to_defaults()
        cfg.set("speech.profile.min_speech_ms", 150)
        cfg.set("speech.vad.end_of_utterance_ms", 2000)
        cfg.set("speech.vad.end_of_utterance_min_ms", 2000)
        cfg.set("speech.vad.end_of_utterance_max_ms", 3000)
        cfg.set("speech.vad.adaptive_short_utterance_enabled", True)
        cfg.set("speech.vad.short_utterance_max_speech_ms", 1800)
        cfg.set("speech.vad.short_utterance_silence_ms", 1200)
        cfg.set("speech.voice_identity.enabled", False)

        orch = VoiceOrchestrator(
            microphone=DummyMicrophone(),
            stt_provider=DummySTT(),
            conversation=MagicMock(),
            config=cfg,
        )
        orch.state = VoiceState.ACTIVE_CONVERSATION

        # Feed 2200ms thoughtful speech (> 1800ms)
        for _ in range(22):
            res = orch.process_stream_chunk(make_chunk(True), VoiceState.ACTIVE_CONVERSATION)
            self.assertIsNone(res)

        # Feed 1500ms pause (> 1200ms, < 2000ms) -> MUST keep recording!
        for _ in range(15):
            res = orch.process_stream_chunk(make_chunk(False), VoiceState.ACTIVE_CONVERSATION)
            self.assertIsNone(res)
        self.assertEqual(orch.utterance_state, UtteranceState.POSSIBLE_END)

        # Feed remaining 500ms to hit 2000ms -> finalizes!
        final = None
        for _ in range(5):
            r = orch.process_stream_chunk(make_chunk(False), VoiceState.ACTIVE_CONVERSATION)
            if r is not None:
                final = r
        self.assertIsNotNone(final)
        self.assertEqual(orch.utterance_state, UtteranceState.IDLE)
        orch.stop()


class TestTurnLatencyTelemetry(unittest.TestCase):
    def test_last_turn_metrics_populated_on_llm_turn(self):
        cfg = ConfigManager()
        cfg.reset_to_defaults()
        cfg.set("speech.tts.enabled", True)
        cfg.set("memory.extraction.enabled", False)

        mock_tts = MagicMock()
        mock_tts.synthesize.return_value = (np.ones(2400, dtype=np.float32) * 0.1, 24000)
        llm = LLMInterface(ChunkedMockLLM(chunks=["Python is a versatile language! ", "It is great for local AI."], delay_per_chunk=0.01))

        conv = ConversationService(
            llm=llm,
            prompt_manager=PromptManager(),
            config=cfg,
            tts_provider=mock_tts,
            audio_player=DummyAudioPlayer(),
            voice_adapter=VoiceAdapter(config=cfg),
        )

        list(conv.generate_reply("Tell me about Python", stream=True))

        metrics = conv.last_turn_metrics
        self.assertIn("llm_ttft_ms", metrics)
        self.assertIn("tts_first_chunk_ms", metrics)
        self.assertIn("total_turn_ms", metrics)
        self.assertGreater(metrics["llm_ttft_ms"], 0.0)
        self.assertGreater(metrics["tts_first_chunk_ms"], 0.0)
        self.assertGreaterEqual(metrics["total_turn_ms"], metrics["llm_ttft_ms"])
        conv.shutdown()


if __name__ == "__main__":
    unittest.main()

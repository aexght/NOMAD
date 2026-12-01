"""
Voice Orchestrator Module

Responsibility: Managing the state machine and flow of a single offline voice interaction.
"""

from enum import Enum, auto
import logging
import time
import threading
import numpy as np
import string
from typing import Optional, Callable

from src.speech.stt import STTProvider
from src.speech.microphone import MicrophoneManager
from src.ai.conversation import ConversationService
from src.speech.vad import VAD
from src.core.config import ConfigManager

logger = logging.getLogger("nomad.VoiceOrchestrator")

class VoiceState(Enum):
    SLEEPING = auto()
    LISTENING_FOR_WAKE = auto()
    ACTIVE_CONVERSATION = auto()
    LISTENING_FOR_USER = auto()
    TRANSCRIBING = auto()
    THINKING = auto()
    SPEAKING = auto()
    ERROR = auto()

class UtteranceState(Enum):
    IDLE = auto()
    RECORDING = auto()
    POSSIBLE_END = auto()

class VoiceOrchestrator:

    """
    Coordinates the microphone, STT, and conversation engines for a continuous voice turn.
    """
    def __init__(
        self,
        microphone: MicrophoneManager,
        stt_provider: STTProvider,
        conversation: ConversationService,
        config: ConfigManager,
        presence_manager = None,
        speaker_verifier = None,
        personalizer = None,
        event_bus = None
    ):
        self.microphone = microphone
        self.stt_provider = stt_provider
        self.conversation = conversation
        self.config = config
        self.presence_manager = presence_manager
        self.event_bus = event_bus or (getattr(presence_manager, '_event_bus', None) if presence_manager else None)
        
        # State machine
        self.state = VoiceState.SLEEPING
        self._state_lock = threading.Lock()
        self.on_state_change: Optional[Callable[[VoiceState], None]] = None
        
        # Continuous loop
        self._stop_event = threading.Event()
        self._thread = None
        
        # VAD with configurable speech profile (fast speech support)
        min_speech_ms = self.config.get("speech.profile.min_speech_ms", 150) if self.config else 150
        min_silence_ms = self.config.get("speech.profile.min_silence_ms", 500) if self.config else 500
        max_recording_ms = self.config.get("speech.profile.max_recording_ms", 10000) if self.config else 10000
        # Natural Pause / End-of-Utterance configuration (Sprint 4AA)
        vad_cfg = self.config.get("speech.vad", {}) if self.config else {}
        eou_min = vad_cfg.get("end_of_utterance_min_ms", 2000)
        eou_max = vad_cfg.get("end_of_utterance_max_ms", 3000)
        raw_eou = vad_cfg.get("end_of_utterance_ms", 2000)
        self.end_of_utterance_ms = max(eou_min, min(eou_max, raw_eou))
        self.end_of_utterance_min_ms = eou_min
        self.end_of_utterance_max_ms = eou_max
        self.wake_silence_ms = vad_cfg.get("wake_silence_ms", 600)
        self.max_utterance_ms = vad_cfg.get("max_utterance_ms", 30000)
        self.adaptive_short_utterance_enabled = bool(vad_cfg.get("adaptive_short_utterance_enabled", True))
        self.short_utterance_max_speech_ms = vad_cfg.get("short_utterance_max_speech_ms", 1800)
        self.short_utterance_silence_ms = vad_cfg.get("short_utterance_silence_ms", 1200)

        self.vad = VAD(
            sample_rate=self.microphone.sample_rate,
            min_speech_ms=min_speech_ms,
            min_silence_ms=min_silence_ms,
            max_recording_ms=max_recording_ms,
            end_of_utterance_ms=self.end_of_utterance_ms,
            adaptive_short_utterance_enabled=self.adaptive_short_utterance_enabled,
            short_utterance_max_speech_ms=self.short_utterance_max_speech_ms,
            short_utterance_silence_ms=self.short_utterance_silence_ms,
        )
        self.barge_in_min_speech_ms = self.config.get("speech.profile.barge_in_min_speech_ms", 400.0) if self.config else 400.0

        # Utterance state machine tracking
        from collections import deque
        self.utterance_state = UtteranceState.IDLE
        self._continuous_silence_frames = 0
        self._total_utterance_frames = 0
        self._speech_frames_in_utterance = 0
        self._audio_buffer = []
        pre_roll_chunks = self.config.get("speech.profile.pre_roll_chunks", 3) if self.config else 3
        self._pre_roll_buffer = deque(maxlen=pre_roll_chunks)

        # Wake phrases

        self.wake_enabled = self.config.get("speech.wake_enabled", True)
        self.wake_phrases = [
            p.lower().translate(str.maketrans('', '', string.punctuation)).strip()
            for p in self.config.get(
                "speech.wake_phrases",
                ["hey nomad", "nomad"]
            )
        ]
        
        # STT for Wake word (using the same provider for now)
        self.stt_wake_provider = self.stt_provider

        # Speaker verification
        from src.speech.speaker_verification import SpeakerVerifier
        self.speaker_verifier = speaker_verifier or SpeakerVerifier(config=self.config)

        # STT Personalization
        from src.speech.personalization import SpeechPersonalizer
        user_profile = getattr(self.conversation, "_user_profile", None)
        self.personalizer = personalizer or SpeechPersonalizer(config=self.config, user_profile=user_profile)
        
        # Greetings and Conversation mode
        from src.ai.greeting import GreetingIntentDetector
        self.greeting_detector = GreetingIntentDetector()
        self.conversation_timeout = self.config.get("speech.voice_mode.conversation_timeout_seconds", 30.0) if self.config else 30.0
        self.last_interaction_time = 0.0
        self._current_generation_turn_id: int = 0
        self._active_gen_thread: Optional[threading.Thread] = None

    def _set_state(self, new_state: VoiceState):
        with self._state_lock:
            if self.state == new_state:
                return
            old_state = self.state
            self.state = new_state
            
            if self.presence_manager:
                from src.core.presence import PresenceState
                mapping = {
                    VoiceState.SLEEPING: PresenceState.IDLE,
                    VoiceState.LISTENING_FOR_WAKE: PresenceState.IDLE,
                    VoiceState.ACTIVE_CONVERSATION: PresenceState.LISTENING,
                    VoiceState.LISTENING_FOR_USER: PresenceState.LISTENING,
                    VoiceState.TRANSCRIBING: PresenceState.PROCESSING,
                    VoiceState.THINKING: PresenceState.THINKING,
                    VoiceState.SPEAKING: PresenceState.SPEAKING,
                    VoiceState.ERROR: PresenceState.ERROR
                }
                if new_state in mapping:
                    self.presence_manager.set_state(mapping[new_state], reason=f"Voice state: {new_state.name}")

            if self.on_state_change:
                try:
                    self.on_state_change(self.state)
                except Exception as e:
                    logger.error(f"Error in state change callback: {e}")

    def start(self):
        """Start the continuous background orchestrator thread."""
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self.microphone.start_stream()
        self.last_interaction_time = time.time()
        self._set_state(VoiceState.LISTENING_FOR_WAKE if self.wake_enabled else VoiceState.ACTIVE_CONVERSATION)
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        
    def stop(self):
        self._stop_event.set()
        self._current_generation_turn_id += 1
        if hasattr(self, 'conversation') and self.conversation:
            if hasattr(self.conversation, "stop_speech"):
                try:
                    self.conversation.stop_speech()
                except Exception as e:
                    logger.debug(f"Stop speech on orchestrator stop error: {e}")
        self.microphone.stop_stream()
        if self._active_gen_thread and self._active_gen_thread.is_alive():
            self._active_gen_thread.join(timeout=1.0)
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)
            
    def _is_wake_phrase(self, text: str) -> tuple[bool, bool]:
        import difflib
        import re
        norm = text.lower().translate(str.maketrans('', '', string.punctuation))
        norm = re.sub(r'\s+', ' ', norm).strip()
        t_words = norm.split()
        if not t_words:
            return False, False
        
        # Check longer phrases first so multi-word wake phrases are evaluated before single words
        sorted_phrases = sorted(self.wake_phrases, key=lambda p: len(p.split()), reverse=True)
        
        for wp in sorted_phrases:
            if wp == norm:
                return True, False
                
            wp_words = wp.split()
            wp_len = len(wp_words)
            wp_str = "".join(wp_words)
            
            # Multi-word wake phrases (e.g. "hey nomad", "okay nomad")
            if wp_len > 1:
                for window_size in [wp_len, wp_len + 1]:
                    if window_size > len(t_words):
                        continue
                    # Only check the beginning of the sentence (first 3 positions)
                    for i in range(min(3, len(t_words) - window_size + 1)):
                        window_str = "".join(t_words[i:i+window_size])
                        ratio = difflib.SequenceMatcher(None, window_str, wp_str).ratio()
                        if ratio >= 0.85:
                            has_extra = len(t_words) > (i + window_size)
                            return True, has_extra
            else:
                # Single-word wake phrase (e.g. "nomad")
                # Safeguards against conversational false activations:
                # 1. Single word MUST be at start of utterance (i == 0) or preceded only by brief interjections ("oh", "ah", "yo")
                # 2. Strict matching ratio (>= 0.90)
                for window_size in [1, 2]:
                    if window_size > len(t_words):
                        continue
                    for i in range(min(2, len(t_words) - window_size + 1)):
                        if i > 0 and t_words[0] not in ("oh", "ah", "yo"):
                            continue
                        window_str = "".join(t_words[i:i+window_size])
                        ratio = difflib.SequenceMatcher(None, window_str, wp_str).ratio()
                        is_match = (ratio >= 0.90) or (window_str in (wp, wp + "s"))
                        if is_match:
                            has_extra = len(t_words) > (i + window_size)
                            return True, has_extra
                        
        return False, False
        
    def _restore_safe_state(self, fallback_state: Optional[VoiceState] = None):
        """Restore a safe voice state after an error without killing the orchestrator loop."""
        with self._state_lock:
            if self.state in (VoiceState.ACTIVE_CONVERSATION, VoiceState.LISTENING_FOR_USER, VoiceState.SPEAKING, VoiceState.THINKING):
                target_state = VoiceState.ACTIVE_CONVERSATION
            elif fallback_state in (VoiceState.ACTIVE_CONVERSATION, VoiceState.LISTENING_FOR_USER):
                target_state = VoiceState.ACTIVE_CONVERSATION
            elif self.wake_enabled:
                target_state = VoiceState.LISTENING_FOR_WAKE
            else:
                target_state = VoiceState.ACTIVE_CONVERSATION
        self._set_state(target_state)

    def _play_wake_ack(self):
        # Generate a short wake ack using TTS (hardcoded or fast path)
        if self.conversation._audio_player and self.conversation._tts_provider and self.conversation._voice_adapter:
            try:
                from src.mood.emotional_state import Mood
                from src.speech.tts import VoiceProfile
                v_state = self.conversation._voice_adapter.get_voice_state(Mood.NEUTRAL, 0.5)
                v_profile = VoiceProfile.from_config(self.config)
                audio_data, sample_rate = self.conversation._tts_provider.synthesize("Yes?", v_state, v_profile)
                if self.event_bus:
                    from src.core.events import Event
                    self.event_bus.publish(Event(event_name="NOMAD_REPLY", source="VoiceOrchestrator", payload={"text": "Yes?"}))
                self._set_state(VoiceState.SPEAKING)
                self.conversation._audio_player.enqueue(audio_data, sample_rate)
                
                time.sleep(0.05)
                while self.conversation._audio_player._is_playing or not self.conversation._audio_player._queue.empty() or len(self.conversation._audio_player._buffer) > 0:
                    if self.state != VoiceState.SPEAKING:
                        break
                    time.sleep(0.1)
                    
                if self.state == VoiceState.SPEAKING:
                    self._set_state(VoiceState.ACTIVE_CONVERSATION)
                    self.last_interaction_time = time.time()
            except Exception as e:
                logger.error(f"Failed to play wake ack: {e}", exc_info=True)
                self._set_state(VoiceState.ACTIVE_CONVERSATION)
                self.last_interaction_time = time.time()
        else:
            self._set_state(VoiceState.ACTIVE_CONVERSATION)
            self.last_interaction_time = time.time()

    def _play_clarification(self):
        import random
        pool = [
            "Sorry, what was that?",
            "I didn't catch that.",
            "Could you say that again?"
        ]
        if not hasattr(self, '_last_clarification'):
            self._last_clarification = None
            
        candidates = [c for c in pool if c != self._last_clarification]
        choice = random.choice(candidates)
        self._last_clarification = choice
        
        if self.conversation._audio_player and self.conversation._tts_provider and self.conversation._voice_adapter:
            try:
                from src.mood.emotional_state import Mood
                from src.speech.tts import VoiceProfile
                v_state = self.conversation._voice_adapter.get_voice_state(Mood.NEUTRAL, 0.5)
                v_profile = VoiceProfile.from_config(self.config)
                audio_data, sample_rate = self.conversation._tts_provider.synthesize(choice, v_state, v_profile)
                self._set_state(VoiceState.SPEAKING)
                self.conversation._audio_player.enqueue(audio_data, sample_rate)
                
                time.sleep(0.05)
                # Wait for it to play
                while self.conversation._audio_player._is_playing or not self.conversation._audio_player._queue.empty() or len(self.conversation._audio_player._buffer) > 0:
                    if self.state != VoiceState.SPEAKING:
                        break
                    time.sleep(0.1)
            except Exception as e:
                logger.error(f"Failed to play clarification: {e}", exc_info=True)

    def _play_fast_response(self, resp: str, mood: str, text: str):
        logger.info(f"Fast Greeting Response: {resp}")
        self.conversation._history.append({"role": "user", "content": text})
        self.conversation._history.append({"role": "assistant", "content": resp})
        
        from src.mood.emotional_state import EmotionalState, Mood
        if self.conversation._mood_engine:
            try:
                m = Mood[mood]
                self.conversation._mood_engine.state = EmotionalState(m, 0.5)
            except KeyError:
                pass
                
        if self.conversation._audio_player and self.conversation._tts_provider and self.conversation._voice_adapter:
            try:
                from src.speech.tts import VoiceProfile
                v_state = self.conversation._voice_adapter.get_voice_state(self.conversation._mood_engine.state.mood if self.conversation._mood_engine else Mood.NEUTRAL, 0.5)
                v_profile = VoiceProfile.from_config(self.config)
                audio_data_tts, sample_rate = self.conversation._tts_provider.synthesize(resp, v_state, v_profile)
                if self.event_bus:
                    from src.core.events import Event
                    self.event_bus.publish(Event(event_name="NOMAD_REPLY", source="VoiceOrchestrator", payload={"text": resp}))
                self._set_state(VoiceState.SPEAKING)
                self.conversation._audio_player.enqueue(audio_data_tts, sample_rate)
                
                time.sleep(0.05)
                # Wait for it to play
                while self.conversation._audio_player._is_playing or not self.conversation._audio_player._queue.empty() or len(self.conversation._audio_player._buffer) > 0:
                    if self.state != VoiceState.SPEAKING:
                        break
                    time.sleep(0.1)
                    
                if self.state == VoiceState.SPEAKING:
                    self._set_state(VoiceState.ACTIVE_CONVERSATION)
                    self.last_interaction_time = time.time()
            except Exception as e:
                logger.error(f"TTS greeting failed: {e}", exc_info=True)
                self._set_state(VoiceState.ACTIVE_CONVERSATION)
                self.last_interaction_time = time.time()
        else:
            self._set_state(VoiceState.ACTIVE_CONVERSATION)
            self.last_interaction_time = time.time()

    def process_stream_chunk(
        self, chunk_flat: np.ndarray, current_state: VoiceState
    ) -> Optional[tuple[np.ndarray, VoiceState]]:
        """
        Process a single audio chunk through the utterance boundary state machine.
        Returns (full_audio, state_to_process) when an utterance is finalized, or None if still accumulating/idle.
        """
        ref_rms = 0.0
        coupling = self.config.get("speech.vad.coupling_factor", 0.15) if self.config else 0.15
        if current_state == VoiceState.SPEAKING and self.conversation._audio_player:
            ref_rms = self.conversation._audio_player.current_playback_rms

        # 1. SPEAKING state (or THINKING while playing search filler/ack) (Barge-in detection gate)
        is_audio_playing_while_thinking = (
            current_state == VoiceState.THINKING
            and getattr(self, "conversation", None) is not None
            and hasattr(self.conversation, "is_speaking")
            and self.conversation.is_speaking()
        )
        if current_state == VoiceState.SPEAKING or is_audio_playing_while_thinking:
            if self.conversation._audio_player:
                ref_rms = self.conversation._audio_player.current_playback_rms
            mic_rms = self.vad.get_rms(chunk_flat)
            noise_floor = self.vad.noise_floor_rms if hasattr(self.vad, 'noise_floor_rms') else 0.005
            snr = 20 * np.log10(mic_rms / noise_floor) if noise_floor > 0.0001 and mic_rms > 0 else 0.0
            snr_threshold = self.config.get("speech.vad.barge_in_snr", 10.0) if self.config else 10.0

            # Must pass BOTH the SNR gate AND the VAD's echo-suppressed adaptive threshold
            vad_is_speech = self.vad.is_chunk_speech(chunk_flat, reference_rms=ref_rms, coupling_factor=coupling)
            is_speech = vad_is_speech and (snr > snr_threshold)
            
            self.vad.process_chunk(chunk_flat, reference_rms=ref_rms, coupling_factor=coupling)

            if is_speech:
                if self.utterance_state == UtteranceState.IDLE:
                    self.utterance_state = UtteranceState.RECORDING
                    self._audio_buffer = list(self._pre_roll_buffer) + [chunk_flat]
                    self._continuous_silence_frames = 0
                    self._total_utterance_frames = len(chunk_flat)
                    logger.info(f"Barge-in candidate detected (SNR: {snr:.1f}dB > {snr_threshold}dB)")
                else:
                    self._audio_buffer.append(chunk_flat)
                    self._total_utterance_frames += len(chunk_flat)

                # Check if speech duration has reached min_barge_in_ms to confirm interrupt
                actual_frames = len(np.concatenate(self._audio_buffer))
                duration_ms = (actual_frames / self.microphone.sample_rate) * 1000
                min_barge_in_ms = getattr(self, "barge_in_min_speech_ms", 400.0)


                if duration_ms >= min_barge_in_ms:
                    candidate_audio = np.concatenate(self._audio_buffer)
                    # Speaker verification for barge-in (only enrolled user can interrupt)
                    if hasattr(self, 'speaker_verifier') and self.speaker_verifier and self.speaker_verifier.is_enabled:
                        is_match, score, reason = self.speaker_verifier.verify(candidate_audio, self.microphone.sample_rate)
                        if not is_match:
                            logger.info(f"Barge-in rejected: speaker verification mismatch ({reason}, score={score:.4f} < {self.speaker_verifier.threshold:.4f})")
                            self.utterance_state = UtteranceState.IDLE
                            self._audio_buffer.clear()
                            self._pre_roll_buffer.clear()
                            return None
                        logger.info(f"Speaker verification PASSED for barge-in (score={score:.4f})")

                    logger.info(f"BARGE-IN CONFIRMED! (Duration: {duration_ms:.0f}ms) — interrupting playback, continuing conversational recording.")
                    self._current_generation_turn_id += 1
                    if hasattr(self.conversation, "stop_speech"):
                        self.conversation.stop_speech()
                    elif self.conversation._audio_player:
                        self.conversation._audio_player.stop()
                    self._set_state(VoiceState.LISTENING_FOR_USER)
                    self._continuous_silence_frames = 0
                    self._speech_frames_in_utterance = self._total_utterance_frames
                    return None
            else:
                # Silence or below SNR during playback
                if self.utterance_state == UtteranceState.RECORDING:
                    # Speech dropped before reaching 400ms -> cancel candidate
                    self.utterance_state = UtteranceState.IDLE
                    self._audio_buffer.clear()
                    self._pre_roll_buffer.clear()
                else:
                    self._pre_roll_buffer.append(chunk_flat)
            return None

        # 2. Listening states: LISTENING_FOR_WAKE, ACTIVE_CONVERSATION, LISTENING_FOR_USER
        if current_state in (VoiceState.LISTENING_FOR_WAKE, VoiceState.ACTIVE_CONVERSATION, VoiceState.LISTENING_FOR_USER):
            self.vad.process_chunk(chunk_flat, reference_rms=ref_rms, coupling_factor=coupling)
            is_speech = self.vad.is_chunk_speech(chunk_flat, reference_rms=ref_rms, coupling_factor=coupling)

            # --- State: IDLE ---
            if self.utterance_state == UtteranceState.IDLE:
                if self.vad.is_speaking:
                    # Speech onset confirmed by VAD (speech >= min_speech_ms)
                    self.utterance_state = UtteranceState.RECORDING
                    self._audio_buffer = list(self._pre_roll_buffer) + [chunk_flat]
                    self._continuous_silence_frames = 0
                    self._total_utterance_frames = len(chunk_flat)
                    self._speech_frames_in_utterance = self.vad.speech_frames
                    logger.info(f"Speech started (UtteranceState.RECORDING, mode: {current_state.name})")
                else:
                    self._pre_roll_buffer.append(chunk_flat)
                return None

            # --- State: RECORDING or POSSIBLE_END ---
            self._audio_buffer.append(chunk_flat)
            self._total_utterance_frames += len(chunk_flat)

            # Safeguard: Maximum utterance duration (15000ms default)
            max_frames = int(self.microphone.sample_rate * (self.max_utterance_ms / 1000.0))
            if self._total_utterance_frames >= max_frames:
                logger.info(f"Maximum utterance duration reached ({self.max_utterance_ms}ms safeguard). Finalizing.")
                return self._finalize_utterance(current_state)

            if is_speech:
                # Active speech chunk
                if self.utterance_state == UtteranceState.POSSIBLE_END:
                    logger.info("Speech resumed! UtteranceState -> RECORDING (silence timer reset).")
                    self.utterance_state = UtteranceState.RECORDING
                self._continuous_silence_frames = 0  # Silence timer resets immediately!
                self._speech_frames_in_utterance += len(chunk_flat)
            else:
                # Silence chunk
                self._continuous_silence_frames += len(chunk_flat)
                if self.utterance_state == UtteranceState.RECORDING:
                    self.utterance_state = UtteranceState.POSSIBLE_END
                    logger.debug("Speech paused. UtteranceState -> POSSIBLE_END")

                # State-aware silence threshold with adaptive short-utterance acceleration
                if current_state == VoiceState.LISTENING_FOR_WAKE:
                    silence_timeout_ms = self.wake_silence_ms
                    speech_duration_s = 0.0
                else:
                    speech_duration_s = self._speech_frames_in_utterance / self.microphone.sample_rate
                    speech_duration_ms = speech_duration_s * 1000.0
                    silence_timeout_ms = self.vad.get_adaptive_silence_ms(
                        speech_duration_ms=speech_duration_ms,
                        default_silence_ms=self.end_of_utterance_ms,
                    )

                timeout_frames = int(self.microphone.sample_rate * (silence_timeout_ms / 1000.0))

                if self._continuous_silence_frames >= timeout_frames:
                    logger.info(
                        f"Continuous silence reached {silence_timeout_ms}ms threshold in {current_state.name} "
                        f"(speech duration: {speech_duration_s:.2f}s). "
                        f"Finalizing utterance."
                    )
                    return self._finalize_utterance(current_state)


        return None

    def _finalize_utterance(self, current_state: VoiceState) -> Optional[tuple[np.ndarray, VoiceState]]:
        """Finalize accumulated audio buffer into a completed utterance candidate."""
        if not self._audio_buffer:
            self.utterance_state = UtteranceState.IDLE
            return None

        full_audio = np.concatenate(self._audio_buffer, axis=0)
        silence_frames = self._continuous_silence_frames
        actual_speech_frames = len(full_audio) - silence_frames

        # Reset state machine
        self.utterance_state = UtteranceState.IDLE
        self._continuous_silence_frames = 0
        self._total_utterance_frames = 0
        self._speech_frames_in_utterance = 0
        self._audio_buffer.clear()
        self._pre_roll_buffer.clear()
        self.vad.reset_state()

        # Filter micro-transients (< 200ms of actual speech)
        if actual_speech_frames < int(self.microphone.sample_rate * 0.20):
            logger.info(f"Candidate rejected (micro-transient: {actual_speech_frames / self.microphone.sample_rate:.2f}s).")
            return None

        logger.info(
            f"Speech finalized. Processing candidate "
            f"(total: {len(full_audio) / self.microphone.sample_rate:.2f}s, "
            f"actual speech: {actual_speech_frames / self.microphone.sample_rate:.2f}s, "
            f"silence: {silence_frames / self.microphone.sample_rate:.2f}s)..."
        )
        return full_audio, current_state

    def _loop(self):
        while not self._stop_event.is_set():
            try:
                with self._state_lock:
                    current_state = self.state

                # Check for conversation timeout (independent of audio chunks)
                # Only timeout if we are strictly waiting for user speech (ACTIVE_CONVERSATION or LISTENING_FOR_USER)
                # Do NOT timeout if Nomad is THINKING, SPEAKING, TRANSCRIBING, or delivering a response.
                is_delivering = False
                if hasattr(self, 'conversation') and self.conversation:
                    if hasattr(self.conversation, 'is_delivering_response'):
                        is_delivering = self.conversation.is_delivering_response()
                    elif hasattr(self.conversation, 'is_speaking'):
                        is_delivering = self.conversation.is_speaking()

                if is_delivering and hasattr(self, 'last_interaction_time'):
                    self.last_interaction_time = time.time()

                if current_state in (VoiceState.ACTIVE_CONVERSATION, VoiceState.LISTENING_FOR_USER) and not is_delivering and hasattr(self, 'last_interaction_time'):
                    if time.time() - self.last_interaction_time > getattr(self, 'conversation_timeout', 30.0):
                        logger.info("Conversation timed out. Returning to wake mode.")
                        self._set_state(VoiceState.LISTENING_FOR_WAKE)
                        current_state = VoiceState.LISTENING_FOR_WAKE

                chunk = self.microphone.read_chunk(timeout=0.1)
                if len(chunk) == 0:
                    continue

                chunk_flat = chunk.flatten()

                candidate = self.process_stream_chunk(chunk_flat, current_state)
                if candidate is not None:
                    full_audio, state_to_process = candidate
                    try:
                        self._process_audio(full_audio, state_to_process)
                    except Exception as e:
                        logger.exception(f"Unexpected error in candidate audio processing: {e}")
                        self._restore_safe_state(state_to_process)
            except Exception as e:
                logger.exception(f"Unexpected error in VoiceOrchestrator loop: {e}")
                self._restore_safe_state()
                time.sleep(0.1)


    def _process_audio(self, audio_data: np.ndarray, state_when_recorded: VoiceState):
        try:
            self._set_state(VoiceState.TRANSCRIBING)
            duration_seconds = len(audio_data) / self.microphone.sample_rate
            t_turn_start = time.perf_counter()
            
            stt_start_time = time.perf_counter()
            try:
                result = self.stt_provider.transcribe(audio_data, self.microphone.sample_rate)
            except Exception as e:
                logger.error(f"STT failed: {e}")
                self._set_state(state_when_recorded)
                return
                
            stt_ms = (time.perf_counter() - stt_start_time) * 1000.0

            # Apply Speech Personalization (Sprint 4Z)
            if hasattr(self, 'personalizer') and self.personalizer:
                result = self.personalizer.personalize(result)

            # Use SpeechUnderstandingEngine
            if not hasattr(self, 'understanding_engine'):
                from src.speech.understanding import SpeechUnderstandingEngine
                self.understanding_engine = SpeechUnderstandingEngine(self.wake_phrases)
                
            from src.speech.understanding import UnderstandingContext, IntentCategory
            context = UnderstandingContext(
                transcription=result,
                duration_seconds=duration_seconds,
                current_state=state_when_recorded,
                peak_rms=float(np.sqrt(np.mean(audio_data**2))) if len(audio_data) > 0 else 0.0
            )
            
            t_und_start = time.perf_counter()
            intent = self.understanding_engine.process(context)
            und_ms = (time.perf_counter() - t_und_start) * 1000.0
            logger.info(f"Speech Understanding: {intent.name} (Text: '{result.text}', duration: {duration_seconds:.2f}s, peak_rms: {context.peak_rms:.4f}, logprob: {result.avg_logprob if hasattr(result, 'avg_logprob') else 'N/A'}, latency: {und_ms:.1f}ms)")
            
            if intent == IntentCategory.NOISE or intent == IntentCategory.UNKNOWN:
                self._set_state(state_when_recorded)
                return
                
            if intent == IntentCategory.LOW_CONFIDENCE:
                logger.info("Low confidence transcription detected. Asking for clarification.")
                self._play_clarification()
                self._set_state(state_when_recorded)
                return
                
            text = result.text

            if state_when_recorded == VoiceState.LISTENING_FOR_WAKE:
                if intent in (IntentCategory.WAKE, IntentCategory.GREETING, IntentCategory.GREETING_AND_QUERY):
                    # Speaker Verification for Wake (Sprint 4Z / Sprint 4AA.1)
                    if hasattr(self, 'speaker_verifier') and self.speaker_verifier and self.speaker_verifier.is_enabled:
                        t_ver_start = time.perf_counter()
                        is_match, score, reason = self.speaker_verifier.verify(audio_data, self.microphone.sample_rate)
                        ver_latency = (time.perf_counter() - t_ver_start) * 1000.0

                        decision = "ACCEPT" if is_match else "REJECT"
                        stt_conf = getattr(result, 'avg_logprob', 'N/A')
                        stt_conf_str = f"{stt_conf:.3f}" if isinstance(stt_conf, (int, float)) else str(stt_conf)

                        logger.info(
                            f"Wake attempt:\n"
                            f"  text: \"{result.text}\"\n"
                            f"  STT confidence/logprob: {stt_conf_str}\n"
                            f"  wake_match: TRUE\n"
                            f"  speaker_score: {score:.4f}\n"
                            f"  threshold: {self.speaker_verifier.threshold:.4f}\n"
                            f"  final_decision: {decision}\n"
                            f"  latency: {ver_latency:.2f}ms"
                        )

                        if not is_match:
                            logger.warning(
                                f"Wake rejected: Speaker verification failed ({reason}, "
                                f"score={score:.4f} < {self.speaker_verifier.threshold:.4f})"
                            )
                            self._set_state(VoiceState.LISTENING_FOR_WAKE)
                            return
                        logger.info(f"Speaker verification PASSED for wake (score={score:.4f} >= {self.speaker_verifier.threshold:.4f})")

                    logger.info("WAKE OR GREETING DETECTED.")
                    self.last_interaction_time = time.time()
                    self._set_state(VoiceState.ACTIVE_CONVERSATION)
                    if self.event_bus:
                        from src.core.events import Event
                        self.event_bus.publish(Event(event_name="USER_SPOKE", source="VoiceOrchestrator", payload={"text": text}))
                    
                    if intent == IntentCategory.WAKE:
                        self._play_wake_ack()
                        return
                    elif intent == IntentCategory.GREETING:
                        greeting_intent, _ = self.greeting_detector.detect_greeting(text)
                        if greeting_intent:
                            resp, mood = self.greeting_detector.get_response(greeting_intent)
                            self._play_fast_response(resp, mood, text)
                        else:
                            self._play_wake_ack()
                        return
                    elif intent == IntentCategory.GREETING_AND_QUERY:
                        # Fall through to LLM
                        pass
                else:
                    # Normal QUERY while sleeping -> Ignore
                    logger.info("Query received while asleep, ignoring to protect privacy.")
                    self._set_state(VoiceState.LISTENING_FOR_WAKE)
                    return
                    
            # If we reach here, we are in ACTIVE_CONVERSATION and have a query to process
            self.last_interaction_time = time.time()
            if self.event_bus and state_when_recorded != VoiceState.LISTENING_FOR_WAKE:
                from src.core.events import Event
                self.event_bus.publish(Event(event_name="USER_SPOKE", source="VoiceOrchestrator", payload={"text": text}))
            
            if self.state in (VoiceState.ACTIVE_CONVERSATION, VoiceState.LISTENING_FOR_USER) or state_when_recorded in (VoiceState.ACTIVE_CONVERSATION, VoiceState.LISTENING_FOR_USER):
                # Deterministic fast router bypassing Qwen
                lower_text = text.lower().strip()
                fast_response = None

                # 1. Deterministic User Identity Query (Sprint 4Z)
                user_profile = getattr(self.conversation, "_user_profile", None)
                if user_profile and hasattr(user_profile, "answer_identity_query"):
                    id_resp = user_profile.answer_identity_query(text)
                    if id_resp:
                        logger.info(f"Fast Identity Response: '{id_resp}'")
                        self._play_fast_response(id_resp, "NEUTRAL", text)
                        return

                # 2. Deterministic Local Awareness Tool Queries (Sprint 4Z)
                tool_manager = getattr(self.conversation, "_tool_manager", None)
                context_router = getattr(self.conversation, "_router", None)
                if tool_manager and context_router:
                    from src.ai.context_router import Route
                    route = context_router.route(text)
                    if route == Route.REALTIME_TOOL:
                        tool_name = context_router.determine_tool(text)
                        tool_resp = tool_manager.execute(tool_name)
                        if tool_resp:
                            if tool_name == "get_current_time":
                                tool_resp = f"The current time is {tool_resp}."
                            elif tool_name == "get_current_date":
                                tool_resp = f"Today is {tool_resp}."
                            logger.info(f"Fast Local Tool Response ({tool_name}): '{tool_resp}'")
                            self._play_fast_response(tool_resp, "NEUTRAL", text)
                            return

                # 3. Simple deterministic counting / math
                if "count from 1 to 10" in lower_text or "count to 10" in lower_text:
                    fast_response = "One, two, three, four, five, six, seven, eight, nine, ten."
                elif "count to 5" in lower_text:
                    fast_response = "One, two, three, four, five."
                elif "what is 2 plus 2" in lower_text:
                    fast_response = "Two plus two is four."
                elif intent == IntentCategory.GREETING:
                    greeting_intent, _ = self.greeting_detector.detect_greeting(text)
                    if greeting_intent:
                        resp, mood = self.greeting_detector.get_response(greeting_intent)
                        self._play_fast_response(resp, mood, text)
                        return

                if fast_response:
                    self._play_fast_response(fast_response, "NEUTRAL", text)
                    return
                    
                self._set_state(VoiceState.THINKING)

                # Hard response deadline: if Qwen takes too long, emit pre-generated ack
                _deadline_ms = (
                    self.config.get("ai.response_deadline_ms", 12000) if self.config else 12000
                )
                _ack_text = (
                    self.config.get("ai.acknowledgement_text", "Give me a second.")
                    if self.config else "Give me a second."
                )
                self._current_generation_turn_id += 1
                gen_turn_id = self._current_generation_turn_id

                _first_audio_event = threading.Event()
                _ack_spoken = threading.Event()

                def _deadline_ack_thread():
                    """Plays soft acknowledgement if Qwen hasn't produced audio within the deadline."""
                    if not _first_audio_event.wait(timeout=_deadline_ms / 1000.0):
                        if self._current_generation_turn_id != gen_turn_id:
                            return
                        if self.state not in (VoiceState.THINKING, VoiceState.SPEAKING):
                            return
                        if _ack_spoken.is_set():
                            return
                        _ack_spoken.set()
                        logger.info(
                            f"Response deadline hit ({_deadline_ms}ms). Playing acknowledgement."
                        )
                        if (
                            self.conversation._audio_player
                            and self.conversation._tts_provider
                            and self.conversation._voice_adapter
                        ):
                            try:
                                from src.mood.emotional_state import Mood
                                from src.speech.tts import VoiceProfile
                                v_state = self.conversation._voice_adapter.get_voice_state(
                                    Mood.NEUTRAL, 0.3
                                )
                                v_profile = VoiceProfile.from_config(self.config)
                                aud, sr = self.conversation._tts_provider.synthesize(
                                    _ack_text, v_state, v_profile
                                )
                                if self._current_generation_turn_id == gen_turn_id:
                                    self.conversation._audio_player.enqueue(aud, sr)
                            except Exception as ack_err:
                                logger.error(f"Ack synthesis failed: {ack_err}")

                threading.Thread(target=_deadline_ack_thread, daemon=True).start()

                # Run generation in a separate thread to not block VAD loop
                def _gen_thread():
                    self._active_gen_thread = threading.current_thread()
                    has_yielded = False
                    start_time = time.perf_counter()
                    llm_ttft_ms = 0.0
                    token_chunks = 0

                    try:
                        for chunk in self.conversation.generate_reply(result.text, stream=True):
                            if self._stop_event.is_set() or self._current_generation_turn_id != gen_turn_id:
                                logger.info("Generation aborted: superseded by newer turn or stop.")
                                break

                            token_chunks += 1
                            if not has_yielded:
                                llm_ttft_ms = (time.perf_counter() - start_time) * 1000.0
                                # Signal deadline ack thread — first audio token arrived
                                _first_audio_event.set()
                                self._set_state(VoiceState.SPEAKING)
                                has_yielded = True

                            if self.state not in (VoiceState.THINKING, VoiceState.SPEAKING):
                                logger.info("Generation interrupted by state change.")
                                break

                        llm_gen_ms = (time.perf_counter() - start_time) * 1000.0
                        # Ensure deadline ack is also cancelled even if generation was fast
                        _first_audio_event.set()
                    except Exception as e:
                        logger.exception(f"Conversation generation failed: {e}")
                        _first_audio_event.set()  # ensure deadline thread exits
                        llm_gen_ms = (time.perf_counter() - start_time) * 1000.0

                    # Wait for complete response delivery:
                    # generation finished AND all queued sentences synthesized AND all audio played
                    max_delivery_timeout = getattr(self, "max_response_delivery_seconds", 600.0)
                    delivery_start = time.perf_counter()

                    while True:
                        if self._stop_event.is_set() or self._current_generation_turn_id != gen_turn_id:
                            break
                        if self.state not in (VoiceState.THINKING, VoiceState.SPEAKING):
                            break

                        is_delivering = (
                            self.conversation.is_delivering_response()
                            if hasattr(self.conversation, "is_delivering_response")
                            else (self.conversation.is_speaking() if hasattr(self.conversation, "is_speaking") else False)
                        )

                        if not is_delivering:
                            break

                        # Watchdog safety to avoid infinite hang in case of driver deadlock
                        if time.perf_counter() - delivery_start > max_delivery_timeout:
                            logger.error(
                                f"Response delivery exceeded maximum safety limit ({max_delivery_timeout}s). Forcing completion."
                            )
                            if hasattr(self.conversation, "stop_speech"):
                                self.conversation.stop_speech()
                            break

                        time.sleep(0.05)

                    total_turn_ms = (time.perf_counter() - t_turn_start) * 1000.0
                    logger.info(
                        f"[TURN_LATENCY_BREAKDOWN] "
                        f"stt={stt_ms:.1f}ms | "
                        f"understanding={und_ms:.1f}ms | "
                        f"ttft={llm_ttft_ms:.1f}ms | "
                        f"llm_gen={llm_gen_ms:.1f}ms ({token_chunks} chunks) | "
                        f"total_turn={total_turn_ms:.1f}ms | "
                        f"model={getattr(self.stt_provider, 'model_size', 'base')}"
                    )

                    # Only transition to ACTIVE_CONVERSATION if this turn is still the active turn
                    # and was not interrupted into LISTENING_FOR_USER or error
                    if not self._stop_event.is_set() and self._current_generation_turn_id == gen_turn_id:
                        if self.state in (VoiceState.SPEAKING, VoiceState.THINKING):
                            self._set_state(VoiceState.ACTIVE_CONVERSATION)
                            if hasattr(self, "last_interaction_time"):
                                self.last_interaction_time = time.time()

                thread = threading.Thread(target=_gen_thread, daemon=True, name="NomadGenThread")
                self._active_gen_thread = thread
                thread.start()
        except Exception as e:
            logger.exception(f"Unexpected error processing candidate audio: {e}")
            self._restore_safe_state(state_when_recorded)

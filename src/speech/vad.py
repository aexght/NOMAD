from typing import Optional
import numpy as np

class VAD:
    def __init__(
        self,
        sample_rate=16000,
        threshold=0.01,
        min_speech_ms=200,
        min_silence_ms=800,
        max_recording_ms=10000,
        end_of_utterance_ms=2000,
        adaptive_short_utterance_enabled=True,
        short_utterance_max_speech_ms=1800,
        short_utterance_silence_ms=1200,
    ):
        self.sample_rate = sample_rate
        self.threshold = threshold
        
        self.min_speech_frames = int(sample_rate * (min_speech_ms / 1000.0))
        self.min_silence_frames = int(sample_rate * (min_silence_ms / 1000.0))
        self.max_recording_frames = int(sample_rate * (max_recording_ms / 1000.0))
        self.end_of_utterance_ms = end_of_utterance_ms
        self.adaptive_short_utterance_enabled = bool(adaptive_short_utterance_enabled)
        self.short_utterance_max_speech_ms = short_utterance_max_speech_ms
        self.short_utterance_silence_ms = short_utterance_silence_ms
        
        self.speech_frames = 0
        self.silence_frames = 0
        self.total_recording_frames = 0
        self.is_speaking = False
        
        # Adaptive noise floor
        self.noise_floor_rms = 0.005
        self.noise_alpha = 0.05 # Learning rate for noise floor
        self.multiplier = 1.5   # Signal must be multiplier x noise_floor

    def get_rms(self, audio_chunk: np.ndarray) -> float:
        """Compute root-mean-square energy of an audio chunk."""
        if audio_chunk is None or len(audio_chunk) == 0:
            return 0.0
        return float(np.sqrt(np.mean(np.square(audio_chunk))))

    def is_chunk_speech(self, audio_chunk: np.ndarray, reference_rms: float = 0.0, coupling_factor: float = 0.1) -> bool:
        """Determine if a single chunk contains speech above adaptive threshold."""
        rms = self.get_rms(audio_chunk)
        base_threshold = max(self.threshold, self.noise_floor_rms * self.multiplier)
        adaptive_threshold = base_threshold + (reference_rms * coupling_factor)
        return rms > adaptive_threshold

    def reset_state(self):
        """Reset internal speech and silence counters."""
        self.speech_frames = 0
        self.silence_frames = 0
        self.total_recording_frames = 0
        self.is_speaking = False

    def get_adaptive_silence_ms(
        self,
        speech_duration_ms: float,
        default_silence_ms: Optional[float] = None,
    ) -> float:
        """
        Return adaptive end-of-utterance silence tolerance in milliseconds.
        When enabled and total speech duration is crisp (250ms <= speech_duration_ms <= short_utterance_max_speech_ms),
        returns short_utterance_silence_ms (~1200ms) for snappier turn handoff.
        Once speech exceeds short_utterance_max_speech_ms, seamlessly falls back to the full
        end-of-utterance pause tolerance (2000-2500ms).
        """
        base_silence = float(default_silence_ms if default_silence_ms is not None else self.end_of_utterance_ms)
        if not self.adaptive_short_utterance_enabled:
            return base_silence
        if 250.0 <= speech_duration_ms <= float(self.short_utterance_max_speech_ms):
            return min(base_silence, float(self.short_utterance_silence_ms))
        return base_silence

    def process_chunk(self, audio_chunk: np.ndarray, reference_rms: float = 0.0, coupling_factor: float = 0.1) -> bool:
        """
        Returns True if the state changed from speaking to not speaking, or vice versa.
        """

        rms = float(np.sqrt(np.mean(np.square(audio_chunk))))
        num_frames = len(audio_chunk)
        
        # Update adaptive noise floor if not currently speaking and no playback
        if not self.is_speaking and reference_rms < 0.001:
            # Gradually adapt noise floor towards current RMS
            self.noise_floor_rms = (1.0 - self.noise_alpha) * self.noise_floor_rms + (self.noise_alpha * rms)
            # Clamp to sensible bounds
            self.noise_floor_rms = max(0.001, min(self.noise_floor_rms, 0.05))
            
        # Calculate final threshold
        base_threshold = max(self.threshold, self.noise_floor_rms * self.multiplier)
        adaptive_threshold = base_threshold + (reference_rms * coupling_factor)
        
        changed = False
        
        if rms > adaptive_threshold:
            self.speech_frames += num_frames
            self.silence_frames = 0
            if not self.is_speaking and self.speech_frames >= self.min_speech_frames:
                self.is_speaking = True
                self.total_recording_frames = self.speech_frames
                changed = True
        else:
            self.silence_frames += num_frames
            self.speech_frames = 0
            if self.is_speaking and self.silence_frames >= self.min_silence_frames:
                self.is_speaking = False
                changed = True
                
        if self.is_speaking:
            self.total_recording_frames += num_frames
            if self.total_recording_frames >= self.max_recording_frames:
                self.is_speaking = False
                changed = True
                self.total_recording_frames = 0
                
        return changed

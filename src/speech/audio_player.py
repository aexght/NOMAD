"""
Audio Player Module

Responsibility: Handles enqueuing and playing synthesized audio streams.
Decouples TTS synthesis from OS-level audio playback.
"""

import queue
import threading
import logging
from abc import ABC, abstractmethod
from typing import Tuple, Any

import sounddevice as sd
import numpy as np

logger = logging.getLogger("nomad.AudioPlayer")

class AudioPlayer(ABC):
    """Abstract interface for playing audio."""
    @abstractmethod
    def enqueue(self, audio_data: Any, sample_rate: int):
        """Queue audio for sequential playback."""
        pass

    @abstractmethod
    def stop(self):
        """Immediately stop playback and clear the queue."""
        pass

    @abstractmethod
    def shutdown(self):
        """Cleanly shut down the audio player."""
        pass


class SounddevicePlayer(AudioPlayer):
    """Plays raw numpy arrays continuously using sounddevice OutputStream."""
    
    def __init__(self, event_bus = None, sample_rate: int = 24000):
        self._event_bus = event_bus
        self._queue = queue.Queue(maxsize=50)
        
        self.sample_rate = sample_rate
        self.current_playback_rms = 0.0
        
        # Audio buffer for the callback
        self._buffer = np.array([], dtype=np.float32)
        self._is_playing = False
        
        self._lock = threading.Lock()
        
        # Try to use WASAPI for higher quality resampling on Windows
        try:
            import sounddevice as sd
            for i, api in enumerate(sd.query_hostapis()):
                if 'WASAPI' in api['name']:
                    sd.default.hostapi = i
                    break
        except Exception:
            pass

        # Start continuous stream
        import sounddevice as sd
        try:
            # Determine actual device used
            output_device = sd.query_devices(kind='output')
            logger.info(f"AudioPlayer selected output device: {output_device['name']} (Sample Rate: {self.sample_rate})")
            
            self._stream = sd.OutputStream(
                samplerate=self.sample_rate,
                channels=1,
                dtype='float32',
                callback=self._audio_callback
            )
        except Exception as e:
            logger.warning(f"Failed to open output stream: {e}")
            self._stream = None
            
        if self._stream:
            self._stream.start()

    def enqueue(self, audio_data: Any, sample_rate: int):
        """Queue a tuple of (numpy_array, sample_rate) for playback."""
        # Note: We assume sample_rate matches self.sample_rate (24000)
        try:
            self._queue.put_nowait(audio_data.flatten())
        except queue.Full:
            logger.warning("Audio queue is full, dropping audio chunk.")

    def _publish_event(self, event_name: str):
        if self._event_bus:
            from src.core.events import Event
            # Use a separate thread to avoid blocking the audio callback
            threading.Thread(
                target=self._event_bus.publish,
                args=(Event(event_name=event_name, source="AudioPlayer"),),
                daemon=True
            ).start()

    def _audio_callback(self, outdata: np.ndarray, frames: int, time_info, status):
        """Called by sounddevice periodically to fill the output buffer."""
        import numpy as np
        if status:
            logger.warning(f"Audio output status: {status}")
            
        # Try to drain the queue into our internal buffer (thread-safe without explicit lock)
        while not self._queue.empty():
            try:
                chunk = self._queue.get_nowait()
                if len(self._buffer) == 0:
                    self._buffer = chunk
                else:
                    self._buffer = np.concatenate((self._buffer, chunk))
            except queue.Empty:
                break
                
        frames_available = len(self._buffer)
        
        # PRE-BUFFERING: Wait until we have at least 1/2 second of audio to avoid underflow stutters,
        # unless we are already playing.
        pre_buffer_frames = self.sample_rate // 2
        
        if not self._is_playing and frames_available > 0 and frames_available < pre_buffer_frames:
            # Not enough data to start playing smoothly yet
            outdata[:] = 0.0
            self.current_playback_rms = 0.0
            return
            
        if frames_available >= frames:
            # We have enough data
            chunk_to_play = self._buffer[:frames]
            self._buffer = self._buffer[frames:]
            outdata[:, 0] = chunk_to_play
            
            if not self._is_playing:
                self._is_playing = True
                self._publish_event("AUDIO_STARTED")
                
            self._starvation_frames = 0
            self.current_playback_rms = float(np.sqrt(np.mean(np.square(chunk_to_play))))
            
        elif frames_available > 0:
            # We have some data, but not enough to fill the block. Pad with zeros.
            chunk_to_play = self._buffer
            self._buffer = np.array([], dtype=np.float32)
            
            outdata[:frames_available, 0] = chunk_to_play
            outdata[frames_available:, 0] = 0.0
            
            if not self._is_playing:
                self._is_playing = True
                self._publish_event("AUDIO_STARTED")
                
            self._starvation_frames = 0
            self.current_playback_rms = float(np.sqrt(np.mean(np.square(chunk_to_play))))
            
        else:
            # No data available
            outdata[:] = 0.0
            self.current_playback_rms = 0.0
            
            if self._is_playing:
                if not hasattr(self, '_starvation_frames'):
                    self._starvation_frames = 0
                self._starvation_frames += frames
                
                # Keep the stream "alive" for up to 1.5 seconds of starvation
                if self._starvation_frames > (self.sample_rate * 1.5):
                    self._is_playing = False
                    self._publish_event("AUDIO_STOPPED")
                    self._starvation_frames = 0

    def stop(self):
        """Immediately stop the current playback and clear the queue."""
        logger.info("Stopping audio playback.")
        with self._lock:
            # Empty the queue safely
            while not self._queue.empty():
                try:
                    self._queue.get_nowait()
                except queue.Empty:
                    break
            # Clear internal buffer
            self._buffer = np.array([], dtype=np.float32)
            self.current_playback_rms = 0.0
            self._starvation_frames = 0
            
            if self._is_playing:
                self._is_playing = False
                self._publish_event("AUDIO_STOPPED")

    def shutdown(self):
        self.stop()
        if self._stream:
            self._stream.stop()
            self._stream.close()

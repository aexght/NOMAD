"""
Microphone Module

Responsibility: Managing hardware audio input streams for explicit push-to-talk recording.
Provides a clean interface for capturing mono 16kHz audio suitable for STT.
"""

import numpy as np
import sounddevice as sd
import collections
import logging
import threading

logger = logging.getLogger("nomad.Microphone")

class MicrophoneManager:
    """Controls audio capture from the physical microphone."""

    def __init__(self, sample_rate: int = 16000, channels: int = 1):
        self.sample_rate = sample_rate
        self.channels = channels
        # Deque is thread-safe for appends and pops from opposite ends
        self._deque = collections.deque(maxlen=200) # Max 200 chunks (10-20 seconds)
        self._is_recording = False
        self._stream = None
        self._lock = threading.Lock()

    def _audio_callback(self, indata, frames, time, status):
        """Called for each audio block by sounddevice. Must be extremely lightweight."""
        if status:
            logger.warning(f"Microphone status: {status}")
        if self._is_recording:
            # Minimal allocation and GIL hold
            self._deque.append(indata.copy())

    def start_stream(self):
        """Open the audio stream continuously."""
        with self._lock:
            if self._is_recording:
                return True

            self._deque.clear()

            self._is_recording = True
            try:
                self._stream = sd.InputStream(
                    samplerate=self.sample_rate,
                    channels=self.channels,
                    dtype='float32',
                    callback=self._audio_callback,
                    blocksize=int(self.sample_rate * 0.1) # 100ms chunks
                )
                self._stream.start()
                input_device = sd.query_devices(kind='input')
                logger.info(f"Microphone stream started using device: {input_device['name']} (Sample Rate: {self.sample_rate})")
                return True
            except Exception as e:
                self._is_recording = False
                logger.error(f"Failed to start microphone stream: {e}")
                return False

    def stop_stream(self):
        """Close the audio stream."""
        with self._lock:
            if not self._is_recording:
                return

            self._is_recording = False
            if self._stream:
                try:
                    self._stream.stop()
                    self._stream.close()
                except Exception as e:
                    logger.error(f"Error closing microphone stream: {e}")
                self._stream = None

            logger.info("Microphone stream stopped.")

    def read_chunk(self, timeout=None) -> np.ndarray:
        """Read a single chunk from the queue. Returns empty array if empty."""
        import time
        if timeout:
            start_time = time.time()
            while len(self._deque) == 0:
                if time.time() - start_time > timeout:
                    return np.array([], dtype=np.float32)
                time.sleep(0.01)
                
        if len(self._deque) > 0:
            return self._deque.popleft()
        return np.array([], dtype=np.float32)

    def start_recording(self) -> bool:
        """Compatibility method for push-to-talk recording."""
        return self.start_stream()

    def stop_recording(self) -> np.ndarray:
        """Compatibility method: stops recording and returns all captured audio."""
        with self._lock:
            chunks = list(self._deque)
            self._deque.clear()
        self.stop_stream()
        if not chunks:
            return np.array([], dtype=np.float32)
        return np.concatenate(chunks, axis=0).flatten()

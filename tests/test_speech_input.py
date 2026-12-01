"""
Unit tests for Speech-To-Text and Microphone abstractions.
Validates STTProvider interface, TranscriptionResult, and Microphone lifecycle.
"""

import unittest
import numpy as np
from src.speech.stt import STTProvider, TranscriptionResult
from src.speech.microphone import MicrophoneManager

class MockSTTProvider(STTProvider):
    def transcribe(self, audio_data: np.ndarray, sample_rate: int) -> TranscriptionResult:
        if audio_data is None or len(audio_data) == 0:
            return TranscriptionResult(text="")
        return TranscriptionResult(text="Mocked text", language="en", duration=1.0)

class TestSpeechInput(unittest.TestCase):
    def test_transcription_result_empty(self):
        res1 = TranscriptionResult(text="")
        self.assertTrue(res1.is_empty)
        
        res2 = TranscriptionResult(text="   \n  ")
        self.assertTrue(res2.is_empty)
        
        res3 = TranscriptionResult(text="Hello")
        self.assertFalse(res3.is_empty)

    def test_stt_provider_abstraction(self):
        stt = MockSTTProvider()
        empty_res = stt.transcribe(np.array([], dtype=np.float32), 16000)
        self.assertTrue(empty_res.is_empty)
        
        valid_res = stt.transcribe(np.array([0.1, 0.2], dtype=np.float32), 16000)
        self.assertFalse(valid_res.is_empty)
        self.assertEqual(valid_res.text, "Mocked text")
        self.assertEqual(valid_res.duration, 1.0)

    def test_microphone_lifecycle(self):
        mic = MicrophoneManager(sample_rate=16000, channels=1)
        
        # Test stop when not recording
        audio = mic.stop_recording()
        self.assertEqual(len(audio), 0)
        
        # Start recording (mocked success/failure based on environment, but logic shouldn't crash)
        success = mic.start_recording()
        
        if success:
            self.assertTrue(mic._is_recording)
            
            # Feed fake audio directly to callback to test chunking
            fake_chunk = np.array([[0.1], [0.2], [0.3]], dtype=np.float32)
            mic._audio_callback(fake_chunk, len(fake_chunk), None, None)
            
            audio = mic.stop_recording()
            self.assertFalse(mic._is_recording)
            self.assertEqual(len(audio), 3)
            self.assertEqual(audio[0], 0.1)

if __name__ == "__main__":
    unittest.main()

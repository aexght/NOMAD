# NOMAD: Baseline Architecture Specification

This document details the baseline architectural subsystems of Project Nomad as established in Sprints 4A through 4AA.1.

---

## 1. Subsystem Architecture Map

```
                                  ┌────────────────────────┐
                                  │      run_nomad.py      │
                                  │   (CLI Entry Point)    │
                                  └───────────┬────────────┘
                                              │
                                  ┌───────────▼────────────┐
                                  │    src.core.Launcher   │
                                  └───────────┬────────────┘
                                              │
     ┌────────────────────────────────────────┼────────────────────────────────────────┐
     │                                        │                                        │
┌────▼─────────────┐                 ┌────────▼────────┐                      ┌────────▼────────┐
│  Audio & Speech  │                 │   AI & Router   │                      │ Memory & State  │
├──────────────────┤                 ├─────────────────┤                      ├─────────────────┤
│ Microphone       │                 │ ContextRouter   │                      │ StorageBackend  │
│ VAD (Pause Gated)│                 │ SystemTools     │                      │ MemoryManager   │
│ SpeakerVerifier  │                 │ EnvironmentTools│                      │ MemoryExtractor │
│ FasterWhisper    │                 │ KnowledgeManager│                      │ UserProfile     │
│ VoiceOrchestrator│                 │ PromptManager   │                      │ MoodEngine      │
│ KokoroProvider   │                 │ LlamaCppProvider│                      │ EventBus        │
│ SounddevicePlayer│                 │ Conversation    │                      │ ShapeController │
└──────────────────┘                 └─────────────────┘                      └─────────────────┘
```

---

## 2. Core Subsystems & Responsibilities

### 2.1 Audio Capture & Playback ([`src/speech/microphone.py`](../src/speech/microphone.py), [`src/speech/audio_player.py`](../src/speech/audio_player.py))
- **Input Stream**: Captures raw audio via `sounddevice.InputStream` at 16,000 Hz, 1 channel, 16-bit PCM float32.
- **Ring Buffer**: Audio frames flow into a thread-safe circular buffer.
- **Acoustic Echo Cancellation (AEC)**: Employs an adaptive coupling subtraction factor (`coupling_factor = 0.15`) to isolate user speech from assistant speaker playback.
- **Barge-In Gating**: Monitors signal-to-noise ratio (`barge_in_snr_db = 10.0`) and minimum speech duration (`barge_in_min_speech_ms = 400ms`). When the user speaks during assistant playback, audio output is immediately flushed and stopped.

### 2.2 Voice Activity Detection (VAD) & Utterance Boundaries ([`src/speech/vad.py`](../src/speech/vad.py))
- **Energy-Based VAD**: Calibrates against ambient room noise.
- **Conversational Pause Tolerance**:
  - `end_of_utterance_ms`: 2,000 ms to 3,000 ms (default: 2,500 ms) to permit natural conversational pauses without premature cut-offs.
  - `wake_silence_ms`: 600 ms.
  - `max_utterance_ms`: 30,000 ms (protects against infinite recording).
- **Pre-Roll Audio**: Maintains a rolling 3-chunk pre-roll cache to ensure the beginning syllable of wake words is never clipped.

### 2.3 Biometric Speaker Verification ([`src/speech/speaker_verification.py`](../src/speech/speaker_verification.py))
- **Feature Extraction**: Extracts a 68-dimensional acoustic feature vector at 16 kHz:
  - 16 Mel-Frequency Cepstral Coefficients (MFCCs) mean (16 dims)
  - 16 MFCCs standard deviation (16 dims)
  - Delta MFCCs mean & std (32 dims)
  - Fundamental pitch (F0) median & std (2 dims)
  - Spectral centroid mean & std (2 dims)
- **Centroid Matching**: Computes cosine similarity between incoming utterance feature vector and enrolled user centroid stored in `memory_data/identity/speaker_profile.npz`.
- **Threshold**: Strict `0.82` threshold. Fail-closed: unverified speech or non-matching voices are rejected before LLM inference.

### 2.4 Speech-to-Text (STT) ([`src/speech/stt.py`](../src/speech/stt.py))
- **Engine**: `faster-whisper` (`WhisperModel`) running locally on CPU (`int8`, 4 threads, `local_files_only=True`).
- **Model**: Default `base` (74M parameters) or `tiny.en` (39M parameters).
- **Quality Metrics**: Filters out hallucinations via `avg_logprob` gating (`-0.65`), `no_speech_threshold` (`0.6`), and `compression_ratio_threshold` (`2.4`).

### 2.5 Local LLM Engine ([`src/ai/providers/llama_cpp.py`](../src/ai/providers/llama_cpp.py))
- **Model**: `models/Qwen3-4B-Q4_K_M.gguf` (2.51 GB) running locally via `llama_cpp.Llama`.
- **Execution**: 4 CPU threads, 4,096 context tokens, temperature 0.7, repeat penalty 1.15. Zero GPU requirements (`gpu_layers: 0`).
- **Background Warm-Up**: Pre-warms model context during application boot to avoid first-turn latency spikes.

### 2.6 Speech Synthesis (TTS) ([`src/speech/tts.py`](../src/speech/tts.py))
- **Engine**: `kokoro_onnx` using `models/tts/kokoro-v0_19.onnx` (24,000 Hz output).
- **Voice Mapping**: Pure single baseline voice (`af_nicole`).
- **Speed & Emotion**: Dynamically scaled by `VoiceAdapter` according to emotional state.

### 2.7 Conversational State Machine ([`src/speech/orchestrator.py`](../src/speech/orchestrator.py))
```mermaid
stateDiagram-v2
    [*] --> IDLE
    IDLE --> LISTENING_FOR_WAKE: Start Audio Loop
    LISTENING_FOR_WAKE --> VERIFYING_SPEAKER: Wake Phrase Detected
    VERIFYING_SPEAKER --> LISTENING_FOR_WAKE: Speaker Reject (< 0.82)
    VERIFYING_SPEAKER --> ACTIVE_CONVERSATION: Speaker Verified (>= 0.82)
    ACTIVE_CONVERSATION --> PROCESSING: User Utterance Complete
    PROCESSING --> SPEAKING: TTS Audio Ready
    SPEAKING --> ACTIVE_CONVERSATION: Playback Finished
    SPEAKING --> PROCESSING: User Barge-In
    ACTIVE_CONVERSATION --> LISTENING_FOR_WAKE: Inactivity Timeout (30s)
```

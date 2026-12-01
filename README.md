# Project NOMAD (Baseline Concept Engine)

## 1. What is NOMAD?
**NOMAD** (Neural Offline Modular Autonomous Device) is a **100% offline-first, private, local AI companion engine** designed to run entirely on consumer CPU hardware (Windows 11, multi-core CPU) without relying on external cloud APIs, internet connectivity, or subscription services.

This repository contains the clean standalone **Baseline Concept Engine**:
- **Full-Duplex Voice Loop**: Wake-phrase detection (`"hey nomad"`, `"nomad"`), continuous active conversation without re-waking, adaptive acoustic echo cancellation (AEC), and SNR-gated barge-in.
- **Biometric Voice Lock**: Fail-closed 68-dimensional acoustic speaker verification (strict `0.82` cosine-similarity threshold).
- **Local Neural Speech & Language**: `faster-whisper` offline STT, `llama-cpp-python` (`Qwen3-4B-Q4_K_M.gguf`) local inference, and `kokoro-onnx` neural TTS (`af_nicole` baseline voice).
- **Emotional Intelligence**: 2D valence-arousal `MoodEngine` and `StyleController` that adapt prompt tone and TTS prosody across turns.
- **Episodic Memory**: Asynchronous SQLite + FTS5 memory extraction and retrieval (`memory_data/nomad_memory.sqlite`).
- **Desktop Presence Surface**: Minimalist Tkinter floating shape indicator (`src/ui/shape/`).
- **Read-Only Local Awareness**: Safe, offline system/environment inspection tools (`src/tools/`).

---

## 2. Core Design Principles
1. **Absolute Offline Privacy**: Zero telemetry, zero external API keys, zero cloud storage. Speech recognition, language modeling, emotional tracking, long-term memory, and speech synthesis execute locally on device.
2. **Strict Single Responsibility**: Each subsystem (`core`, `speech`, `ai`, `memory`, `mood`, `tools`, `ui`) owns a single domain and communicates via `EventBus`.
3. **Fail-Closed Voice Security**: When `speech.voice_identity.enabled` is `true`, missing or mismatched speaker profiles block wake/barge-in before LLM inference.

---

## 3. Directory Layout
- `run_nomad.py`: Production CLI runtime launcher.
- `config/settings.json`: Baseline NOMAD configuration (`af_nicole` single voice, `0.82` speaker threshold, `nomad` personality).
- `config/local_settings.example.json`: Example local override configuration.
- `personalities/nomad.json`: Nomad 1.0 personality definition.
- `src/`: Modular core (`core/`, `speech/`, `ai/`, `memory/`, `mood/`, `tools/`, `ui/`, `utils/`).
- `docs/`:
  - [`ARCHITECTURE_BASELINE.md`](docs/ARCHITECTURE_BASELINE.md): Subsystem architecture and conversational state machine.
  - [`VOICE_AND_EMOTIONS.md`](docs/VOICE_AND_EMOTIONS.md): Kokoro TTS pipeline, 2D MoodEngine, and desktop shape presence.
  - [`MEMORY_AND_STORAGE.md`](docs/MEMORY_AND_STORAGE.md): SQLite schema and asynchronous background memory extractor.
- `scripts/run_nomad_baseline.ps1`: PowerShell launcher script.
- `models/`: Local model placement directory (see [`models/README.md`](models/README.md)).
- `memory_data/`: Local SQLite databases and enrolled speaker profile (git-ignored).
- `tests/`: Offline baseline unit test suite.

---

## 4. Local Setup & Launch

### Prerequisites
- Python 3.11+ (Windows 11 recommended for desktop audio & Tkinter shape overlay)
- `espeak-ng` installed on the system PATH (required by `kokoro-onnx` phonemization)

### 1. Install Python Dependencies
```powershell
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Place Local Models in `models/`
Download or copy the required offline models into `models/` (see [`models/README.md`](models/README.md) for exact filenames):
- `models/Qwen3-4B-Q4_K_M.gguf`
- `models/tts/kokoro-v0_19.onnx`
- `models/tts/voices.bin`
- `models/tts/voices.json`

### 3. Launch NOMAD
Run directly with Python:
```powershell
python -u run_nomad.py
```
Or via the PowerShell launcher:
```powershell
.\scripts\run_nomad_baseline.ps1
```
Optional CLI flags:
- `--no-ui`: Disable the floating Tkinter presence overlay.
- `--no-voice`: Disable the microphone voice loop (text/testing mode).
- `--debug`: Enable verbose `DEBUG` console logging.

### 4. Run Baseline Unit Tests
```powershell
python -m unittest discover -s tests -p "test_*.py"
```

# Local Models Directory

Large binary model files are excluded from version control. Place the required offline models in this directory before running NOMAD:

## 1. Local LLM (`llama-cpp-python`)
- `models/Qwen3-4B-Q4_K_M.gguf` — Quantized Qwen3-4B GGUF model (Q4_K_M, ~2.5 GB, configured via `ai.model` in `config/settings.json`).

## 2. Neural TTS (`kokoro-onnx`)
Place the Kokoro ONNX runtime assets inside `models/tts/`:
- `models/tts/kokoro-v0_19.onnx` — Kokoro v0.19 ONNX acoustic model (~310 MB)
- `models/tts/voices.bin` — Pre-packed Kokoro speaker embeddings (includes `af_nicole`)
- `models/tts/voices.json` — Voice index metadata

## 3. Speech-to-Text (`faster-whisper`)
`faster-whisper` loads the configured model (`speech.stt.model`, default `"base"`) with `local_files_only=True` from your local HuggingFace / CTranslate2 cache once pre-cached.

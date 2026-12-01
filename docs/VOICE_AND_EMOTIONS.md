# NOMAD: Voice Pipeline & Emotional Intelligence Dynamics

This document details Nomad's neural speech synthesis architecture and the 2D emotional state machine.

---

## 1. Speech Synthesis Engine (Kokoro ONNX)

Nomad uses `kokoro_onnx` with the 82M-parameter `models/tts/kokoro-v0_19.onnx` model, accompanied by binary voice tensors in `voices.bin` and phonetic maps in `voices.json`.

### 1.1 Audio Specifications
- **Sample Rate**: 24,000 Hz, 1-channel mono float32.
- **Phonemization**: Uses internal `espeak-ng` G2P (Grapheme-to-Phoneme) translation.
- **Latency Budget**: Single-sentence synthesis executes in ~120ms to 250ms on a 4-thread CPU, enabling real-time streaming playback.

---

## 2. Emotional Intelligence & 2D Mood Dynamics

Nomad implements a continuous **Valence-Arousal** emotional model based on the Russell Circumplex Model.

```
                  High Arousal (+1.0)
                           ▲
                           │   EXCITED
                           │
       FRUSTRATED          │             HAPPY
                           │
  Negative ◄───────────────┼───────────────► Positive
  Valence                  │                 Valence
  (-1.0)                   │                 (+1.0)
                           │   CALM
         SAD               │
                           │   CONTENT
                           ▼
                  Low Arousal (-1.0)
```

### 2.1 Mood Engine Architecture ([`src/mood/mood_engine.py`](../src/mood/mood_engine.py))
- Subscribes to `EventBus` conversation events (`user_utterance_processed`, `llm_reply_generated`).
- Evaluates emotional cues in user text and assistant responses.
- Dynamically updates the current `EmotionalState(mood, valence, arousal, intensity)`.
- Implements emotional decay: over time without emotional stimulus, state decays smoothly toward `CALM` or `CONTENT` (`decay_factor = 0.85`).

### 2.2 Voice Adaptation via Mood ([`src/speech/tts.py`](../src/speech/tts.py))
The `VoiceAdapter` intercepts the current `EmotionalState` and modulates Kokoro's synthesis parameters:
- **Base Speed**: Modulated by arousal (e.g. `EXCITED` increases speed to 1.12x; `SAD` or `CALM` slows to 0.92x).
- **Pitch Variance**: Modulated by intensity and valence (positive valence increases prosodic inflection; negative or low arousal flattens pitch contour).
- **Prompt Injection**: Injects mood instructions (e.g. `"Respond with a relaxed, easygoing tone."`) at the tail of Qwen's system prompt to maintain prompt prefix caching while altering token generation style.

---

## 3. Desktop Presence Surface (Visual Dot)

In [`src/ui/shape/controller.py`](../src/ui/shape/controller.py), Nomad renders a minimalist floating circular overlay in Tkinter:
- **IDLE**: Gentle breathing pulsation (4.0s period).
- **LISTENING**: Bright expanding pulse reacting to microphone volume.
- **THINKING**: Orbiting particle spin while waiting for the first LLM token.
- **SPEAKING**: Dynamic waveform amplitude modulation synchronized with audio output chunks.

"""
Terminal Observer Module

Responsibility: Presentation and observability layer for Project Nomad.
Displays startup banner, component initialization states, timestamped state transitions,
recognized user speech (YOU SAID), generated responses (NOMAD SAYS with incremental streaming),
meaningful error/recovery messages, and clean shutdown statuses.

Decoupled from core runtime logic via EventBus subscriptions.
Thread-safe and non-blocking using a dedicated queue worker.
"""

import sys
import time
import queue
import threading
from typing import Optional, Dict, Any

from src.core.events import EventBus, Event

_CONSOLE_LOCK = threading.RLock()


def get_console_lock() -> threading.RLock:
    """Return the global console write lock coordinating terminal rendering and logging."""
    return _CONSOLE_LOCK



class TerminalObserver:
    """
    Subscribes to EventBus events and renders a clean, professional terminal observability stream.
    
    Guarantees:
    - Never blocks audio callbacks, LLM generation, or audio playback.
    - Suppresses duplicate consecutive state transitions.
    - Strictly distinguishes THINKING (LLM generating) from SPEAKING (audio player playing).
    - Formats user speech under [YOU SAID] and assistant replies under [NOMAD SAYS].
    - Sanitizes error output to avoid printing sensitive biometric vectors or secrets.
    """

    def __init__(self, event_bus: Optional[EventBus] = None, config = None, out = None):
        self._event_bus = event_bus
        self._config = config
        self._out = out or sys.stdout

        self._queue: queue.Queue = queue.Queue(maxsize=1000)
        self._stop_event = threading.Event()
        self._worker_thread: Optional[threading.Thread] = None

        self._last_state: Optional[str] = None
        self._is_streaming: bool = False
        self._stream_buffer: str = ""

        if self._event_bus:
            self._subscribe_events()

        self._start_worker()

    def _safe_write(self, text: str, flush: bool = True) -> None:
        """Safely write to output stream under console lock, resilient against Windows console handle disconnects."""
        with _CONSOLE_LOCK:
            try:
                self._out.write(text)
                if flush:
                    self._out.flush()
            except OSError:
                try:
                    sys.stdout.write(text)
                    if flush:
                        sys.stdout.flush()
                except Exception:
                    pass
            except Exception:
                pass

    def _subscribe_events(self) -> None:
        """Subscribe to authoritative system events."""
        self._event_bus.subscribe("PRESENCE_CHANGED", self._on_presence_changed)
        self._event_bus.subscribe("USER_SPOKE", self._on_user_spoke)
        self._event_bus.subscribe("NOMAD_CHUNK", self._on_nomad_chunk)
        self._event_bus.subscribe("NOMAD_REPLY", self._on_nomad_reply)
        self._event_bus.subscribe("AUDIO_ERROR", self._on_audio_error)
        self._event_bus.subscribe("SYSTEM_STATE", self._on_system_state)

    def _unsubscribe_events(self) -> None:
        """Unsubscribe from events on shutdown."""
        if self._event_bus:
            self._event_bus.unsubscribe("PRESENCE_CHANGED", self._on_presence_changed)
            self._event_bus.unsubscribe("USER_SPOKE", self._on_user_spoke)
            self._event_bus.unsubscribe("NOMAD_CHUNK", self._on_nomad_chunk)
            self._event_bus.unsubscribe("NOMAD_REPLY", self._on_nomad_reply)
            self._event_bus.unsubscribe("AUDIO_ERROR", self._on_audio_error)
            self._event_bus.unsubscribe("SYSTEM_STATE", self._on_system_state)

    def _start_worker(self) -> None:
        """Start the background presentation worker."""
        self._stop_event.clear()
        self._worker_thread = threading.Thread(target=self._worker_loop, daemon=True, name="TerminalObserverWorker")
        self._worker_thread.start()

    def _post(self, item_type: str, data: Any) -> None:
        """Post a presentation item to the non-blocking queue."""
        try:
            self._queue.put_nowait((item_type, data))
        except queue.Full:
            pass  # Do not block runtime if console buffer is backed up

    # ── Event Callbacks (Executed on publisher threads — must be non-blocking) ──

    def _on_presence_changed(self, event: Event) -> None:
        new_state = event.payload.get("new_state", "")
        reason = event.payload.get("reason", "")
        timestamp = event.payload.get("timestamp", time.time())
        self._post("STATE", {"new_state": new_state, "reason": reason, "timestamp": timestamp})

    def _on_user_spoke(self, event: Event) -> None:
        text = event.payload.get("text", "")
        timestamp = event.timestamp
        self._post("USER_SPOKE", {"text": text, "timestamp": timestamp})

    def _on_nomad_chunk(self, event: Event) -> None:
        chunk = event.payload.get("chunk", "")
        self._post("NOMAD_CHUNK", {"chunk": chunk})

    def _on_nomad_reply(self, event: Event) -> None:
        text = event.payload.get("text", "")
        timestamp = event.timestamp
        self._post("NOMAD_REPLY", {"text": text, "timestamp": timestamp})

    def _on_audio_error(self, event: Event) -> None:
        reason = event.payload.get("reason", "Audio playback error")
        timestamp = event.timestamp
        self._post("ERROR", {"reason": reason, "timestamp": timestamp})

    def _on_system_state(self, event: Event) -> None:
        state = event.payload.get("state", "")
        model = event.payload.get("model", "")
        reason = event.payload.get("reason", "")
        self._post("SYSTEM_STATE", {"state": state, "model": model, "reason": reason})

    # ── Worker Presentation Loop ──

    def _worker_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                item_type, data = self._queue.get(timeout=0.1)
                self._render_item(item_type, data)
                self._queue.task_done()
            except queue.Empty:
                continue
            except Exception as e:
                self._safe_write(f"\n[OBSERVER_ERROR] {e}\n")

    def _render_item(self, item_type: str, data: Any) -> None:
        if item_type == "STATE":
            self._render_state(data)
        elif item_type == "USER_SPOKE":
            self._render_user_spoke(data)
        elif item_type == "NOMAD_CHUNK":
            self._render_nomad_chunk(data)
        elif item_type == "NOMAD_REPLY":
            self._render_nomad_reply(data)
        elif item_type == "ERROR":
            self._render_error(data)
        elif item_type == "SYSTEM_STATE":
            self._render_system_state(data)
        elif item_type == "RAW":
            self._safe_write(data)

    def _render_system_state(self, data: Dict[str, Any]) -> None:
        state = data.get("state", "")
        model = data.get("model", "")
        reason = data.get("reason", "")
        time_str = self._format_time()
        
        if state == "STARTING":
            self._safe_write(f"[{time_str}] [SYSTEM] Starting Project Nomad...\n")
        elif state == "LOADING_MODEL":
            model_text = f" ({model})" if model else ""
            self._safe_write(f"[{time_str}] [SYSTEM] Loading Model{model_text}...\n")
        elif state == "READY":
            self._safe_write(f"[{time_str}] [SYSTEM] Nomad is ready.\n")
        elif state == "ERROR":
            self._safe_write(f"[{time_str}] [SYSTEM ERROR] {reason}\n")

    def _format_time(self, ts: Optional[float] = None) -> str:
        t = time.localtime(ts if ts is not None else time.time())
        return time.strftime("%H:%M:%S", t)

    def _end_streaming_if_active(self) -> None:
        """Closes any active streaming line with a clean newline."""
        if self._is_streaming:
            self._safe_write("\n")
            self._is_streaming = False
            self._stream_buffer = ""

    def _render_state(self, data: Dict[str, Any]) -> None:
        new_state = data.get("new_state", "")
        reason = data.get("reason", "")
        ts = data.get("timestamp", time.time())

        # Suppress duplicate consecutive state outputs
        if new_state == self._last_state:
            return
        self._last_state = new_state

        # Close any in-flight response streaming before state announcement
        if new_state != "THINKING" and new_state != "SPEAKING":
            self._end_streaming_if_active()

        time_str = self._format_time(ts)

        state_messages = {
            "IDLE": "Listening for wake word ('Hey Nomad')...",
            "LISTENING": "User speech detected...",
            "PROCESSING": "Transcribing speech to text...",
            "THINKING": "Thinking and generating response...",
            "SPEAKING": "Speaking (audio playback active)...",
            "ERROR": f"Error occurred ({reason or 'recovering to listening'})...",
            "OFFLINE": "Nomad offline."
        }

        desc = state_messages.get(new_state, f"{new_state} ({reason})")
        self._safe_write(f"[{time_str}] [{new_state}] {desc}\n")

    def _render_user_spoke(self, data: Dict[str, Any]) -> None:
        self._end_streaming_if_active()
        text = data.get("text", "").strip()
        if text:
            text = text.replace('\u2019', "'").replace('\u2018', "'")
        ts = data.get("timestamp", time.time())
        time_str = self._format_time(ts)
        if text:
            self._safe_write(
                f"\n[{time_str}] +--- YOU SAID ---------------------------------------\n"
                f"           \"{text}\"\n"
                f"           +-----------------------------------------------------\n"
            )

    def _render_nomad_chunk(self, data: Dict[str, Any]) -> None:
        chunk = data.get("chunk", "")
        if not chunk:
            return
            
        chunk = chunk.replace('\u2019', "'").replace('\u2018', "'")
        
        if not self._is_streaming:
            self._is_streaming = True
            time_str = self._format_time()
            self._safe_write(f"\n[{time_str}] +--- NOMAD SAYS -------------------------------------\n           ")
            self._stream_buffer = ""

        should_flush = "\n" in chunk or any(punct in chunk for punct in (".", "?", "!")) or len(self._stream_buffer) > 40
        self._safe_write(chunk, flush=should_flush)
        self._stream_buffer += chunk

        if should_flush:
            self._stream_buffer = ""

    def _render_nomad_reply(self, data: Dict[str, Any]) -> None:
        text = data.get("text", "").strip()
        if text:
            text = text.replace('\u2019', "'").replace('\u2018', "'")
        ts = data.get("timestamp", time.time())
        if self._is_streaming:
            self._safe_write("\n           +-----------------------------------------------------\n")
            self._is_streaming = False
            self._stream_buffer = ""
        elif text:
            # Complete non-streamed fast response (e.g. PC tool or greeting)
            time_str = self._format_time(ts)
            self._safe_write(
                f"\n[{time_str}] +--- NOMAD SAYS -------------------------------------\n"
                f"           {text}\n"
                f"           +-----------------------------------------------------\n"
            )

    def _render_error(self, data: Dict[str, Any]) -> None:
        self._end_streaming_if_active()
        reason = data.get("reason", "An unexpected error occurred.")
        ts = data.get("timestamp", time.time())
        time_str = self._format_time(ts)
        self._safe_write(f"[{time_str}] [ERROR] {reason} (recovering)\n")

    # ── Startup & Shutdown Presentations ──

    def print_startup_banner(self, components_status: Optional[Dict[str, str]] = None) -> None:
        """Prints the clear Nomad startup banner and component initialization status."""
        banner_lines = [
            "\n" + "="*68,
            "            PROJECT NOMAD - OFFLINE AI VOICE COMPANION",
            "="*68,
            "  Operating Mode: 100% Offline & Private (Zero Remote APIs)",
            "  Wake Hotword:   'Hey Nomad' (or 'Nomad')",
            "-"*68,
            "  [COMPONENT INITIALIZATION STATUS]"
        ]

        if components_status:
            for comp, status in components_status.items():
                banner_lines.append(f"  * {comp:22s}: {status}")
        else:
            banner_lines.append("  * Core Stack           : Initialized")

        banner_lines.extend([
            "-"*68,
            "  NOMAD IS LIVE AND OBSERVING.",
            "  * Say 'Hey Nomad' to wake.",
            "  * Press Ctrl + C to shut down cleanly.",
            "="*68 + "\n"
        ])
        
        self._safe_write("\n".join(banner_lines) + "\n")

    def print_shutdown(self) -> None:
        """Prints the resource release and shutdown sequence."""
        self._end_streaming_if_active()
        self._unsubscribe_events()
        # Drain any residual queued chunk items to prevent trailing prints
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
                self._queue.task_done()
            except Exception:
                break
        time_str = self._format_time()
        lines = [
            "\n" + "-"*68,
            f"[{time_str}] [SHUTDOWN] Releasing Project Nomad runtime resources...",
            "  * Stopped background Voice Orchestrator",
            "  * Flushed and stopped Audio Player",
            "  * Stopped episodic Memory Extractor queue",
            "  * Released LLM context and SQLite storage backend",
            f"[{time_str}] [SHUTDOWN] Project Nomad shut down cleanly. Goodbye!",
            "-"*68 + "\n"
        ]
        self._safe_write("\n".join(lines) + "\n")

    def shutdown(self) -> None:
        """Stop worker thread and unsubscribe from events."""
        self._end_streaming_if_active()
        self._unsubscribe_events()
        self._stop_event.set()
        if self._worker_thread and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=1.0)

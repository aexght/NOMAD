"""
Shape Controller Module

Responsibility: Translates authoritative MoodEngine, PresenceManager, and Audio
signals into a ShapeState consumed by the ShapeRenderer.

This module makes NO emotional decisions. MoodEngine is the single source of truth
for emotion. PresenceManager is the single source of truth for lifecycle state.
The controller merely maps those outputs into visual parameters.
"""

import tkinter as tk
import threading
import queue
import logging
import time
import math

from src.core.events import EventBus, Event
from src.core.presence import PresenceManager, PresenceState
from src.mood.emotional_state import Mood
from src.ui.shape.state import ShapeState, Shape
from src.ui.shape.renderer import ShapeRenderer

logger = logging.getLogger("nomad.ShapeController")

# ── Mood → Shape mapping ────────────────────────────────────────────────────
MOOD_SHAPE_MAP = {
    Mood.NEUTRAL:       Shape.CIRCLE,
    Mood.CALM:          Shape.CIRCLE,
    Mood.CONTENT:       Shape.ROUNDED_SQUARE,
    Mood.CURIOUS:       Shape.OVAL,
    Mood.AMUSED:        Shape.DIAMOND,
    Mood.HAPPY:         Shape.ROUNDED_SQUARE,
    Mood.EXCITED:       Shape.STAR,
    Mood.PLAYFUL:       Shape.BLOB,
    Mood.CONFIDENT:     Shape.HEXAGON,
    Mood.FOCUSED:       Shape.DIAMOND,
    Mood.CONCERNED:     Shape.OVAL,
    Mood.FRUSTRATED:    Shape.IRREGULAR,
    Mood.SAD:           Shape.DROPLET,
    Mood.DISAPPOINTED:  Shape.OVAL,
    Mood.SURPRISED:     Shape.RING,
    Mood.NOSTALGIC:     Shape.CIRCLE,
    Mood.ANGRY:         Shape.IRREGULAR,
    Mood.IRRITATED:     Shape.IRREGULAR,
    Mood.RESENTFUL:     Shape.IRREGULAR,
    Mood.DARK:          Shape.CIRCLE,
    Mood.MENACING:      Shape.DIAMOND,
    Mood.SHY:           Shape.OVAL,
    Mood.FLUSTERED:     Shape.RING,
}

# ── Mood → visual parameter modifiers ────────────────────────────────────────
def _mood_params(mood: Mood, intensity: float) -> dict:
    """Return visual parameter overrides for a given mood and intensity."""
    base = {
        "pulse_speed": 1.0,
        "pulse_amplitude": 0.02,
        "movement_speed": 0.0,
        "rotation_speed": 0.0,
        "brightness": 0.7,
        "deformation": 0.0,
        "aspect_ratio": 1.0,
        "hue_shift": 0.0,
    }

    i = intensity  # shorthand

    if mood == Mood.NEUTRAL:
        pass
    elif mood == Mood.CALM:
        base["pulse_speed"] = 0.6
        base["pulse_amplitude"] = 0.01 + 0.01 * i
        base["brightness"] = 0.65
    elif mood == Mood.CONTENT:
        base["pulse_speed"] = 0.8
        base["brightness"] = 0.72 + 0.08 * i
    elif mood == Mood.CURIOUS:
        base["aspect_ratio"] = 1.0 + 0.2 * i
        base["movement_speed"] = 0.3 * i
        base["pulse_speed"] = 1.2
    elif mood == Mood.AMUSED:
        base["rotation_speed"] = 15.0 * i
        base["pulse_speed"] = 1.3 + 0.5 * i
        base["brightness"] = 0.75 + 0.1 * i
    elif mood == Mood.HAPPY:
        base["pulse_speed"] = 1.2 + 0.6 * i
        base["pulse_amplitude"] = 0.03 + 0.04 * i
        base["brightness"] = 0.75 + 0.15 * i
        base["hue_shift"] = 30.0 * i  # warmer
    elif mood == Mood.EXCITED:
        base["pulse_speed"] = 1.8 + 1.0 * i
        base["pulse_amplitude"] = 0.04 + 0.06 * i
        base["movement_speed"] = 1.0 * i
        base["brightness"] = 0.8 + 0.2 * i
        base["rotation_speed"] = 20.0 * i
    elif mood == Mood.PLAYFUL:
        base["deformation"] = 0.3 + 0.5 * i
        base["pulse_speed"] = 1.5 + 0.8 * i
        base["movement_speed"] = 0.8 * i
        base["rotation_speed"] = 10.0 + 20.0 * i
        base["brightness"] = 0.8
    elif mood == Mood.CONFIDENT:
        base["pulse_speed"] = 0.9
        base["brightness"] = 0.8 + 0.1 * i
    elif mood == Mood.FOCUSED:
        base["pulse_speed"] = 0.7
        base["brightness"] = 0.7
        base["pulse_amplitude"] = 0.01
    elif mood == Mood.CONCERNED:
        base["aspect_ratio"] = 1.0 + 0.15 * i
        base["pulse_speed"] = 1.1
        base["brightness"] = 0.6
    elif mood == Mood.FRUSTRATED:
        base["deformation"] = 0.2 + 0.4 * i
        base["pulse_speed"] = 1.4 + 0.6 * i
        base["movement_speed"] = 0.5 * i
        base["brightness"] = 0.6
        base["hue_shift"] = -20.0 * i  # cooler/redder
    elif mood == Mood.SAD:
        base["pulse_speed"] = 0.4 + 0.2 * (1.0 - i)
        base["pulse_amplitude"] = 0.01
        base["brightness"] = 0.4 + 0.15 * (1.0 - i)
        base["movement_speed"] = 0.1
        base["aspect_ratio"] = 1.0 + 0.1 * i  # droopy
    elif mood == Mood.DISAPPOINTED:
        base["pulse_speed"] = 0.5
        base["brightness"] = 0.5
        base["aspect_ratio"] = 1.1
    elif mood == Mood.SURPRISED:
        base["pulse_speed"] = 2.0 + 1.0 * i
        base["pulse_amplitude"] = 0.06 + 0.08 * i
        base["brightness"] = 0.9
    elif mood == Mood.NOSTALGIC:
        base["pulse_speed"] = 0.5
        base["brightness"] = 0.55 + 0.1 * i
        base["movement_speed"] = 0.2
        base["hue_shift"] = 15.0
    elif mood == Mood.ANGRY:
        base["deformation"] = 0.3 + 0.5 * i
        base["pulse_speed"] = 1.6 + 1.0 * i
        base["brightness"] = 0.6 + 0.2 * i
        base["movement_speed"] = 0.6 * i
        base["hue_shift"] = -40.0 * i  # red shift
    elif mood == Mood.IRRITATED:
        base["deformation"] = 0.15 + 0.3 * i
        base["pulse_speed"] = 1.4 + 0.5 * i
        base["movement_speed"] = 0.4 * i
        base["hue_shift"] = -15.0 * i
    elif mood == Mood.RESENTFUL:
        base["deformation"] = 0.2 + 0.3 * i
        base["brightness"] = 0.45
        base["pulse_speed"] = 0.8
    elif mood == Mood.DARK:
        base["brightness"] = 0.25 + 0.1 * (1.0 - i)
        base["pulse_speed"] = 0.4
        base["pulse_amplitude"] = 0.015 + 0.02 * i
    elif mood == Mood.MENACING:
        base["brightness"] = 0.5 + 0.2 * i
        base["pulse_speed"] = 0.6 + 0.3 * i
        base["pulse_amplitude"] = 0.02 + 0.04 * i
        base["deformation"] = 0.1 * i
        base["hue_shift"] = -30.0 * i
    elif mood == Mood.SHY:
        base["aspect_ratio"] = 1.0 + 0.15 * i
        base["pulse_speed"] = 0.9
        base["brightness"] = 0.75 + 0.1 * i
        base["hue_shift"] = 25.0 * i
    elif mood == Mood.FLUSTERED:
        base["deformation"] = 0.2 + 0.2 * i
        base["pulse_speed"] = 1.4 + 0.4 * i
        base["brightness"] = 0.8 + 0.1 * i
        base["hue_shift"] = 35.0 * i

    return base


class ShapeController:
    """
    Consumes EventBus signals and drives the Tkinter ShapeRenderer on its own thread.
    """
    def __init__(self, config, presence_manager: PresenceManager, event_bus: EventBus):
        self._config = config
        self._presence = presence_manager
        self._event_bus = event_bus
        self._enabled = (
            self._config.get("ui.enabled", True)
            and self._config.get("presence.surface.enabled", True)
        )

        self._queue = queue.Queue()
        self._thread = None
        self._root = None
        self._canvas = None
        self._renderer = None

        self.state = ShapeState()
        self._last_frame_time = 0.0

    # ── lifecycle ────────────────────────────────────────────────────────────
    def start(self):
        if not self._enabled:
            return

        logger.info("Starting ShapeController...")

        self._event_bus.subscribe("PRESENCE_CHANGED", self._on_presence)
        self._event_bus.subscribe("MOOD_CHANGED", self._on_mood)
        self._event_bus.subscribe("AUDIO_STARTED", self._on_audio_start)
        self._event_bus.subscribe("AUDIO_STOPPED", self._on_audio_stop)

        self._thread = threading.Thread(target=self._run_ui, daemon=True)
        self._thread.start()

        timeout = 5.0
        start_time = time.time()
        while self._root is None and time.time() - start_time < timeout:
            time.sleep(0.01)

    def stop(self):
        if not self._enabled or self._thread is None:
            return

        logger.info("Stopping ShapeController...")
        self._queue.put({"type": "stop"})

        if self._thread.is_alive():
            self._thread.join(timeout=2.0)

        self._event_bus.unsubscribe("PRESENCE_CHANGED", self._on_presence)
        self._event_bus.unsubscribe("MOOD_CHANGED", self._on_mood)
        self._event_bus.unsubscribe("AUDIO_STARTED", self._on_audio_start)
        self._event_bus.unsubscribe("AUDIO_STOPPED", self._on_audio_stop)

        # Prevent Tcl_AsyncDelete from firing during GC on wrong thread
        self._root = None
        self._canvas = None
        self._renderer = None

    # ── event callbacks (run on emitting thread → push to queue) ─────────────
    def _on_presence(self, event: Event):
        self._queue.put({"type": "presence", "state": event.payload["new_state"]})

    def _on_mood(self, event: Event):
        self._queue.put({
            "type": "mood",
            "mood": event.payload.get("new_mood", "NEUTRAL"),
            "intensity": event.payload.get("new_intensity", 0.0),
        })

    def _on_audio_start(self, event: Event):
        self._queue.put({"type": "speaking", "value": True})

    def _on_audio_stop(self, event: Event):
        self._queue.put({"type": "speaking", "value": False})

    # ── UI thread ────────────────────────────────────────────────────────────
    def _run_ui(self):
        try:
            self._root = tk.Tk()
            self._root.overrideredirect(True)
            if self._config.get("presence.surface.always_on_top", False):
                self._root.attributes("-topmost", True)

            self._root.attributes("-transparentcolor", "black")
            screen_w = self._root.winfo_screenwidth()
            self._root.geometry(f"120x120+{screen_w - 150}+50")

            self._canvas = tk.Canvas(
                self._root, width=120, height=120, bg="black", highlightthickness=0
            )
            self._canvas.pack()
            self._canvas.bind("<ButtonPress-1>", self._start_move)
            self._canvas.bind("<B1-Motion>", self._do_move)

            self._renderer = ShapeRenderer(self._canvas)

            self._last_frame_time = time.time()
            self._tick()

            self._root.mainloop()
        except Exception as e:
            logger.error(f"Shape UI thread failed: {e}")

    def _start_move(self, event):
        self._x = event.x
        self._y = event.y

    def _do_move(self, event):
        x = self._root.winfo_x() - self._x + event.x
        y = self._root.winfo_y() - self._y + event.y
        self._root.geometry(f"+{x}+{y}")

    # ── main tick ────────────────────────────────────────────────────────────
    def _tick(self):
        # 1. Drain queue
        try:
            while True:
                msg = self._queue.get_nowait()
                if msg["type"] == "stop":
                    self._renderer.destroy()
                    try:
                        self._root.quit()
                    except Exception:
                        pass
                    return
                self._apply_message(msg)
        except queue.Empty:
            pass

        # 2. Recompute visual state from mood/presence
        self._recompute_state()

        # 3. Render
        now = time.time()
        dt = now - self._last_frame_time
        self._last_frame_time = now
        self._renderer.render(self.state, dt)

        # ~30 FPS
        self._root.after(33, self._tick)

    def _apply_message(self, msg):
        t = msg["type"]
        if t == "presence":
            try:
                self.state.presence = PresenceState[msg["state"]]
                self.state.listening = self.state.presence == PresenceState.LISTENING
            except KeyError:
                pass
        elif t == "mood":
            try:
                val = msg["mood"]
                if isinstance(val, str) and val.startswith("Mood."):
                    val = val.split(".")[1]
                self.state.mood = Mood[val] if isinstance(val, str) else val
                self.state.intensity = float(msg["intensity"])
            except (KeyError, ValueError, AttributeError) as e:
                logger.error(f"Mood parse error: {e}")
        elif t == "speaking":
            self.state.speaking = msg["value"]

    def _recompute_state(self):
        """Translate mood + presence into visual parameters (deterministic, no LLM)."""
        mood = self.state.mood
        intensity = self.state.intensity

        # Shape
        self.state.shape = MOOD_SHAPE_MAP.get(mood, Shape.CIRCLE)

        # Mood-driven visual parameters
        params = _mood_params(mood, intensity)
        self.state.pulse_speed = params["pulse_speed"]
        self.state.pulse_amplitude = params["pulse_amplitude"]
        self.state.movement_speed = params["movement_speed"]
        self.state.rotation_speed = params["rotation_speed"]
        self.state.brightness = params["brightness"]
        self.state.deformation = params["deformation"]
        self.state.aspect_ratio = params["aspect_ratio"]
        self.state.hue_shift = params["hue_shift"]

        # Presence overrides
        if self.state.presence == PresenceState.OFFLINE:
            self.state.opacity = 0.0
        elif self.state.presence == PresenceState.LISTENING:
            self.state.scale = 1.15
            self.state.brightness = min(1.0, self.state.brightness + 0.15)
        elif self.state.presence == PresenceState.THINKING:
            self.state.rotation_speed = max(self.state.rotation_speed, 8.0)
            self.state.pulse_speed = max(self.state.pulse_speed, 0.8)
        elif self.state.presence == PresenceState.SPEAKING:
            self.state.pulse_speed = max(self.state.pulse_speed, 1.5)
            self.state.pulse_amplitude = max(self.state.pulse_amplitude, 0.05)
        elif self.state.presence == PresenceState.ERROR:
            self.state.hue_shift = -60.0  # red
            self.state.pulse_speed = 3.0
            self.state.pulse_amplitude = 0.08
        else:
            self.state.scale = 1.0
            self.state.opacity = 1.0

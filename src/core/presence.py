"""
Presence Manager Module

Responsibility: Maintains the persistent sense of Nomad's presence (IDLE, THINKING, SPEAKING, etc.),
tracks idle time, and emits operational presence events.
"""

from enum import Enum, auto
import time
import threading
import logging
from typing import Optional, Dict

from src.core.events import EventBus, Event

logger = logging.getLogger("nomad.PresenceManager")

class PresenceState(Enum):
    OFFLINE = auto()
    IDLE = auto()
    LISTENING = auto()
    PROCESSING = auto()
    THINKING = auto()
    SPEAKING = auto()
    ERROR = auto()

class PresenceManager:
    """Manages the current active state of the Nomad persona."""
    
    def __init__(self, config=None, event_bus: Optional[EventBus] = None):
        self._config = config
        self._event_bus = event_bus
        self._enabled = self._config.get("presence.enabled", True) if self._config else True
        
        self.state = PresenceState.IDLE
        self.previous_state = PresenceState.IDLE
        self.last_transition_time = time.time()
        self.last_activity_time = time.time()
        
        self._lock = threading.RLock()
        
        if self._event_bus:
            # Subscribe to external events that dictate presence
            self._event_bus.subscribe("USER_ACTIVITY", self._on_user_activity)
            self._event_bus.subscribe("AUDIO_STARTED", self._on_audio_started)
            self._event_bus.subscribe("AUDIO_STOPPED", self._on_audio_stopped)
            self._event_bus.subscribe("AUDIO_ERROR", self._on_audio_error)

    def set_state(self, new_state: PresenceState, reason: str = ""):
        """Deterministically transitions to a new state and emits an event."""
        if not self._enabled:
            return
            
        with self._lock:
            if self.state == new_state:
                return
                
            # Normalize invalid transitions (Step 6)
            # E.g., if we are ERROR, we can only go to IDLE.
            if self.state == PresenceState.ERROR and new_state not in (PresenceState.IDLE, PresenceState.OFFLINE):
                logger.debug(f"Invalid transition from ERROR to {new_state}. Normalizing to IDLE first.")
                self.set_state(PresenceState.IDLE, reason="Forced recovery")
            
            # Allow the transition
            self.previous_state = self.state
            self.state = new_state
            
            now = time.time()
            self.last_transition_time = now
            
            # If Nomad is doing something active, that also counts as activity
            if new_state in (PresenceState.LISTENING, PresenceState.SPEAKING, PresenceState.THINKING):
                self.last_activity_time = now
                
            logger.info(f"Presence changed: {self.previous_state.name} -> {self.state.name} ({reason})")
            
            if self._event_bus:
                event = Event(
                    event_name="PRESENCE_CHANGED",
                    source="PresenceManager",
                    payload={
                        "previous_state": self.previous_state.name,
                        "new_state": self.state.name,
                        "timestamp": now,
                        "reason": reason
                    }
                )
                self._event_bus.publish(event)
                
    def get_idle_duration(self) -> float:
        """Returns the number of seconds since the last recorded activity."""
        with self._lock:
            return time.time() - self.last_activity_time

    def mark_activity(self):
        """Explicitly update the last activity timestamp (e.g. user typing)."""
        if not self._enabled:
            return
        with self._lock:
            self.last_activity_time = time.time()
            
    def _on_user_activity(self, event: Event):
        self.mark_activity()
        
    def _on_audio_started(self, event: Event):
        self.set_state(PresenceState.SPEAKING, reason="Audio playback started")
        
    def _on_audio_stopped(self, event: Event):
        # When voice mode is enabled, VoiceOrchestrator is the authoritative source for state transitions.
        # When voice mode is disabled (text/UI mode or tests), transition back to IDLE.
        voice_mode = self._config.get("speech.voice_mode.enabled", False) if self._config else False
        if not voice_mode:
            with self._lock:
                if self.state == PresenceState.SPEAKING:
                    self.set_state(PresenceState.IDLE, reason="Audio playback finished")
                
    def _on_audio_error(self, event: Event):
        self.set_state(PresenceState.ERROR, reason="Audio playback failed")
        voice_mode = self._config.get("speech.voice_mode.enabled", False) if self._config else False
        if not voice_mode:
            # Automatic recovery to IDLE when voice mode is not active
            threading.Timer(0.1, lambda: self.set_state(PresenceState.IDLE, reason="Auto-recovery from audio error")).start()

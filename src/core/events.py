"""
Events Module

Responsibility: Managing the event bus for pub/sub communication between loosely coupled modules.
"""

import uuid
import threading
import logging
from datetime import datetime
from typing import Dict, List, Callable, Any

# Logging will be configured centrally via LoggerManager


class Event:
    """
    Represents a discrete occurrence within the system.
    
    Fields:
    - event_id (str): A unique identifier for the event instance.
    - event_name (str): The type or name of the event (e.g., 'SYSTEM_START').
    - timestamp (float): Unix timestamp when the event was created.
    - source (str): The name of the module or component that emitted the event.
    - payload (Dict[str, Any]): The data associated with the event.
    """
    def __init__(self, event_name: str, source: str, payload: Dict[str, Any] = None):
        self.event_id: str = str(uuid.uuid4())
        self.event_name: str = event_name
        self.timestamp: float = datetime.now().timestamp()
        self.source: str = source
        self.payload: Dict[str, Any] = payload if payload is not None else {}
        
    def __str__(self) -> str:
        return f"<Event {self.event_name} | Source: {self.source} | ID: {self.event_id[:8]}>"

class EventBus:
    """
    Thread-safe message broker facilitating decoupled communication between modules.
    Every module must communicate ONLY through this EventBus.
    """
    def __init__(self):
        # Map of event_name -> list of callback functions
        self._subscribers: Dict[str, List[Callable[[Event], None]]] = {}
        
        # Reentrant lock ensuring thread-safety during subscription and publishing
        self._lock: threading.RLock = threading.RLock()
        
        self._logger = logging.getLogger("nomad.EventBus")
        
    def subscribe(self, event_name: str, callback: Callable[[Event], None]) -> None:
        """
        Subscribe a callback function to a specific event type.
        
        Args:
            event_name (str): The name of the event to listen for.
            callback (Callable[[Event], None]): The function to execute when the event occurs.
        """
        with self._lock:
            if event_name not in self._subscribers:
                self._subscribers[event_name] = []
            if callback not in self._subscribers[event_name]:
                self._subscribers[event_name].append(callback)
                
    def unsubscribe(self, event_name: str, callback: Callable[[Event], None]) -> None:
        """
        Unsubscribe a specific callback from an event.
        
        Args:
            event_name (str): The name of the event.
            callback (Callable[[Event], None]): The previously subscribed callback.
        """
        with self._lock:
            if event_name in self._subscribers:
                if callback in self._subscribers[event_name]:
                    self._subscribers[event_name].remove(callback)
                    
    def publish(self, event: Event) -> None:
        """
        Publish an event, notifying all subscribed callbacks in a thread-safe manner.
        
        Args:
            event (Event): The event object containing the payload and metadata.
        """
        # Debug trace for published events (keeps console stream clean)
        self._logger.debug(f"Published event: '{event.event_name}' from '{event.source}'")
        
        with self._lock:
            # Copy the callback list so subscribers can't mutate the list during iteration
            callbacks = self._subscribers.get(event.event_name, []).copy()
            
        for callback in callbacks:
            try:
                callback(event)
            except Exception as e:
                # Catching and logging exceptions to prevent one failing callback from breaking others
                self._logger.error(f"Error in callback {callback.__name__} for event {event.event_name}: {e}")
                
    def clear(self) -> None:
        """
        Remove all subscribers from the Event Bus. Useful for teardown or testing.
        """
        with self._lock:
            self._subscribers.clear()
            self._logger.info("Event bus cleared of all subscribers.")
            
    def list_subscribers(self) -> Dict[str, int]:
        """
        Return a map of event names to the number of active subscribers.
        
        Returns:
            Dict[str, int]: A dictionary mapping event names to subscriber counts.
        """
        with self._lock:
            return {event_name: len(callbacks) for event_name, callbacks in self._subscribers.items()}

# ==========================================
# Example Usage
# ==========================================
if __name__ == "__main__":
    import time
    
    # Initialize the core infrastructure
    bus = EventBus()
    
    # 1. Define mock callbacks
    def on_system_start(event: Event):
        print(f"\\n[Callback] System is initializing... Payload: {event.payload}")
        
    def on_user_spoke(event: Event):
        print(f"[Callback] Hearing user speech... '{event.payload.get('text')}'")
        
    def on_user_spoke_analytics(event: Event):
        print(f"[Callback Analytics] Logging speech event timestamp: {event.timestamp}")
        
    # 2. Modules subscribe to the events they care about
    bus.subscribe("SYSTEM_START", on_system_start)
    bus.subscribe("USER_SPOKE", on_user_spoke)
    bus.subscribe("USER_SPOKE", on_user_spoke_analytics)
    
    print(f"Active Subscribers: {bus.list_subscribers()}")
    
    # 3. Simulate modules emitting events (publishing)
    print("\\n--- Simulating SYSTEM_START ---")
    start_event = Event(event_name="SYSTEM_START", source="Launcher", payload={"version": "0.1.0"})
    bus.publish(start_event)
    
    time.sleep(0.5)
    
    print("\\n--- Simulating USER_SPOKE ---")
    speech_event = Event(event_name="USER_SPOKE", source="Microphone", payload={"text": "Hello, Nomad."})
    bus.publish(speech_event)
    
    # 4. Unsubscribe demonstration
    print("\\n--- Unsubscribing Analytics ---")
    bus.unsubscribe("USER_SPOKE", on_user_spoke_analytics)
    
    speech_event_2 = Event(event_name="USER_SPOKE", source="Microphone", payload={"text": "How are you doing?"})
    bus.publish(speech_event_2)
    
    # 5. Clear all subscriptions
    print("\\n--- Clearing Event Bus ---")
    bus.clear()
    print(f"Active Subscribers: {bus.list_subscribers()}")

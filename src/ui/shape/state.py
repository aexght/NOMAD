"""
Shape State Module

Responsibility: Defining the visual state representation for Nomad's shape-shifting
desktop presence. This is a pure data structure — it does NOT compute emotion or presence.

The ShapeController translates MoodEngine/PresenceManager outputs into this state.
The ShapeRenderer consumes this state to draw geometry.
"""

from dataclasses import dataclass, field
from enum import Enum
from src.core.presence import PresenceState
from src.mood.emotional_state import Mood


class Shape(Enum):
    """Geometric forms Nomad can adopt."""
    CIRCLE = "CIRCLE"
    ROUNDED_SQUARE = "ROUNDED_SQUARE"
    DIAMOND = "DIAMOND"
    HEXAGON = "HEXAGON"
    OVAL = "OVAL"
    BLOB = "BLOB"
    STAR = "STAR"
    RING = "RING"
    IRREGULAR = "IRREGULAR"
    DROPLET = "DROPLET"


@dataclass
class ShapeState:
    """
    Complete visual state consumed by the ShapeRenderer.

    All fields are continuously interpolated targets — the renderer
    smoothly transitions between successive ShapeState snapshots.
    """
    # Core identity
    shape: Shape = Shape.CIRCLE
    presence: PresenceState = PresenceState.IDLE
    mood: Mood = Mood.NEUTRAL
    intensity: float = 0.0

    # Geometry
    radius: float = 20.0          # base radius in canvas pixels
    scale: float = 1.0            # multiplier (voice activity, emphasis)
    rotation: float = 0.0         # degrees
    deformation: float = 0.0      # 0.0 = perfect shape, 1.0 = maximally deformed
    aspect_ratio: float = 1.0     # width/height stretch (1.0 = symmetric)

    # Animation
    pulse_speed: float = 1.0      # breathing/pulse Hz multiplier
    pulse_amplitude: float = 0.02 # fraction of radius
    movement_speed: float = 0.0   # lateral drift pixels/sec
    rotation_speed: float = 0.0   # degrees/sec

    # Appearance
    brightness: float = 0.7       # 0.0–1.0
    opacity: float = 1.0          # 0.0–1.0
    hue_shift: float = 0.0        # degrees offset from base cyan hue

    # Activity
    speaking: bool = False
    listening: bool = False
    activity_level: float = 0.0   # 0.0–1.0 voice/mic amplitude

    # Transition
    transition_duration: float = 0.4  # seconds to morph between shapes

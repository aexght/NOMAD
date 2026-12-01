"""
Emotional State Module

Responsibility: Defining and representing the quantitative data structure of an emotion.
"""

from enum import Enum
from dataclasses import dataclass
import time

class Mood(Enum):
    NEUTRAL = "NEUTRAL"
    CALM = "CALM"
    CONTENT = "CONTENT"
    CURIOUS = "CURIOUS"
    AMUSED = "AMUSED"
    HAPPY = "HAPPY"
    EXCITED = "EXCITED"
    PLAYFUL = "PLAYFUL"
    SHY = "SHY"
    FLUSTERED = "FLUSTERED"
    CONFIDENT = "CONFIDENT"
    FOCUSED = "FOCUSED"
    CONCERNED = "CONCERNED"
    FRUSTRATED = "FRUSTRATED"
    SAD = "SAD"
    DISAPPOINTED = "DISAPPOINTED"
    SURPRISED = "SURPRISED"
    NOSTALGIC = "NOSTALGIC"
    ANGRY = "ANGRY"
    IRRITATED = "IRRITATED"
    RESENTFUL = "RESENTFUL"
    DARK = "DARK"
    MENACING = "MENACING"

@dataclass
class EmotionalState:
    """Data representation of current emotional metrics."""
    mood: Mood = Mood.NEUTRAL
    intensity: float = 0.0
    last_updated: float = 0.0

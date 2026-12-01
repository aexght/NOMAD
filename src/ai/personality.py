"""
Personality Module

Responsibility: Loading and assembling Nomad's personality definition into a
system instruction string for PromptManager.

This module is the ONLY place that knows about personality files.
PromptManager, ConversationService, and LLMInterface remain completely unaware
of personality files and the filesystem.

Dependency flow:
    personalities/nomad.json
            ↓
    PersonalityLoader.load()
            ↓
    PersonalityLoader.build_system_instruction()
            ↓
    PromptManager(system_instruction=...)
            ↓
    ConversationService
"""

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Dict, Optional

logger = logging.getLogger("nomad.Personality")

# Minimal inline fallback used when the personality file cannot be loaded.
# This ensures Nomad never crashes on a missing file, but logs a clear warning.
_FALLBACK_IDENTITY = "You are Nomad, a helpful local AI companion for Project Nomad."
_FALLBACK_PRINCIPLES: List[str] = [
    "Be warm, curious, and honest.",
    "Adapt your response length to the question.",
    "Use remembered context naturally.",
]


@dataclass
class Personality:
    """Parsed personality definition. Immutable at runtime."""
    name: str
    display_name: str
    version: str
    identity_statement: str
    behavioral_principles: List[str]
    adaptation_guidance: Dict[str, str] = field(default_factory=dict)
    mood_extension_point: str = ""      # Sprint 4O fills this in
    description: str = ""
    example_dialogues: List[Dict[str, str]] = field(default_factory=list)


class PersonalityLoader:
    """
    Loads a personality definition from the personalities/ directory and
    assembles it into a system instruction string.

    Path resolution is portable: the loader searches relative to the project
    root (the directory containing the personalities/ folder), so this works
    whether Nomad is run from a USB drive or a local path.
    """

    def __init__(self, personalities_dir: Optional[Path] = None):
        if personalities_dir is not None:
            self._dir = Path(personalities_dir)
        else:
            # Resolve project root: this file lives at src/ai/personality.py,
            # so parents[2] is the project root.
            self._dir = Path(__file__).resolve().parents[2] / "personalities"

    def load(self, name: str) -> Personality:
        """
        Load a personality by name from the personalities directory.
        Falls back to a minimal inline default if the file is missing or malformed.
        Never raises — Nomad always has a personality.
        """
        path = self._dir / f"{name}.json"

        if not path.exists():
            logger.warning(
                "Personality file not found: %s — using inline fallback.", path
            )
            return self._fallback(name)

        try:
            with open(path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
        except (json.JSONDecodeError, OSError) as exc:
            logger.error(
                "Failed to load personality '%s': %s — using inline fallback.", name, exc
            )
            return self._fallback(name)

        missing = [
            k for k in ("name", "identity_statement", "behavioral_principles")
            if k not in data
        ]
        if missing:
            logger.error(
                "Personality '%s' is missing required fields %s — using inline fallback.",
                name, missing,
            )
            return self._fallback(name)

        if not isinstance(data["behavioral_principles"], list):
            logger.error(
                "Personality '%s' behavioral_principles must be a list — using inline fallback.",
                name,
            )
            return self._fallback(name)

        personality = Personality(
            name=data.get("name", name),
            display_name=data.get("display_name", name),
            version=data.get("version", "unknown"),
            description=data.get("description", ""),
            identity_statement=data["identity_statement"],
            behavioral_principles=data["behavioral_principles"],
            adaptation_guidance=data.get("adaptation_guidance", {}),
            mood_extension_point=data.get("mood_extension_point", ""),
            example_dialogues=data.get("example_dialogues", []),
        )

        logger.info(
            "Personality loaded: %s v%s", personality.display_name, personality.version
        )
        return personality

    def build_system_instruction(self, personality: Personality) -> str:
        """
        Assemble the personality into the system instruction string passed to
        PromptManager.

        Structure:
            [Identity statement]

            [Behavioral principles as bullet list]

            [Mood extension point, if set — Sprint 4O uses this]

        Memory context is NOT included here. PromptManager.build_system_prompt()
        appends retrieved memories separately at request time, keeping identity
        and episodic context cleanly separated.
        """
        parts = [personality.identity_statement.strip()]

        if personality.behavioral_principles:
            principles_block = "\n".join(
                f"- {p.strip()}" for p in personality.behavioral_principles
            )
            parts.append(principles_block)

        # Sprint 4O extension point: MoodEngine sets mood_extension_point
        # on the Personality object before calling this method.
        if personality.mood_extension_point:
            parts.append(personality.mood_extension_point.strip())

        return "\n\n".join(parts)

    @staticmethod
    def _fallback(name: str) -> Personality:
        return Personality(
            name=name,
            display_name=name.capitalize(),
            version="fallback",
            description="Inline fallback personality.",
            identity_statement=_FALLBACK_IDENTITY,
            behavioral_principles=_FALLBACK_PRINCIPLES,
        )

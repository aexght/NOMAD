"""
User Identity Profile Module

Responsibility: Managing first-class, deterministic user identity and preferences.
Separate from episodic MemoryManager: holds stable, frequently needed user facts
that can be answered instantly without invoking LLM reasoning.
"""

import os
import json
import logging
from pathlib import Path
from typing import Dict, Any, Optional, List

logger = logging.getLogger("nomad.UserProfile")

DEFAULT_PROFILE = {
    "name": "User",
    "preferred_name": "User",
    "speech_style": "natural",
    "communication_preferences": {
        "conciseness": "high",
        "tone": "direct and natural"
    },
    "active_projects": ["Project Nomad"],
    "computer_preferences": {
        "os": "Windows",
        "shell": "PowerShell"
    },
    "speech_corrections": {
        "rem": "RAM"
    },
    "custom_facts": {}
}

class UserProfile:
    """
    Manages persistent local user identity and deterministic query answers.
    Persisted to JSON in memory_data/identity/user_profile.json.
    """

    def __init__(self, file_path: str = "memory_data/identity/user_profile.json", config = None):
        self.file_path = Path(file_path)
        self.config = config
        self._data: Dict[str, Any] = {}
        self.load()

    def load(self) -> None:
        """Load profile from disk or initialize with defaults."""
        if self.file_path.is_file():
            try:
                with open(self.file_path, "r", encoding="utf-8") as f:
                    self._data = json.load(f)
                logger.info(f"Loaded user profile for '{self.name}' from {self.file_path}")
                return
            except Exception as e:
                logger.warning(f"Error reading user profile at {self.file_path}: {e}. Initializing defaults.")

        # Fallback to default profile
        self._data = dict(DEFAULT_PROFILE)
        self.save()

    def save(self) -> bool:
        """Persist profile data to disk."""
        try:
            self.file_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.file_path, "w", encoding="utf-8") as f:
                json.dump(self._data, f, indent=4)
            return True
        except Exception as e:
            logger.error(f"Failed to save user profile to {self.file_path}: {e}")
            return False

    @property
    def name(self) -> str:
        return self._data.get("name", "User")

    @property
    def preferred_name(self) -> str:
        return self._data.get("preferred_name", self.name)

    @property
    def active_projects(self) -> List[str]:
        return self._data.get("active_projects", [])

    def get_speech_corrections(self) -> Dict[str, str]:
        return self._data.get("speech_corrections", {})

    def get_fact(self, key: str, default: Any = None) -> Any:
        """Retrieve a specific fact from profile."""
        if key in self._data:
            return self._data[key]
        return self._data.get("custom_facts", {}).get(key, default)

    def set_fact(self, key: str, value: Any) -> None:
        """Set or update a specific fact in profile."""
        if key in self._data:
            self._data[key] = value
        else:
            if "custom_facts" not in self._data:
                self._data["custom_facts"] = {}
            self._data["custom_facts"][key] = value
        self.save()

    def answer_identity_query(self, query: str) -> Optional[str]:
        """
        Deterministically answer common identity questions without LLM inference.
        Returns response string if query matches an identity fact, else None.
        """
        q = query.lower().strip()

        # Assistant identity
        if any(p in q for p in ["who are you", "what is your name", "what's your name", "what should i call you", "are you nomad", "your name"]):
            return "I'm Nomad! Your local offline AI companion."

        # Nickname queries
        if any(p in q for p in ["what is my nickname", "what's my nickname", "my nickname", "do you know my nickname", "nickname"]):
            nickname = self.get_fact("nickname")
            if nickname:
                return f"Your nickname is {nickname}."
            return f"I usually call you {self.preferred_name}!"

        # User name queries
        if any(p in q for p in ["what is my name", "what's my name", "who am i", "do you know my name", "my name is"]):
            return f"Your name is {self.preferred_name}."

        # Project queries
        if any(p in q for p in ["what project", "what are my projects", "active projects", "what am i working on"]):
            if self.active_projects:
                projs = ", ".join(self.active_projects)
                return f"You are currently working on {projs}."
            return "You haven't listed any active projects in your profile yet."

        # Preferences
        if "my preferences" in q or "communication preference" in q:
            prefs = self._data.get("communication_preferences", {})
            conc = prefs.get("conciseness", "high")
            tone = prefs.get("tone", "direct")
            return f"Your preferences are set to {conc} conciseness with a {tone} tone."

        if "speaking style" in q or "speech style" in q:
            style = self._data.get("speech_style", "fast")
            return f"Your speaking style is configured as {style}."

        return None

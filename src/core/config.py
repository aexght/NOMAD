"""
Config Module

Responsibility: Loading, saving, validating, and providing thread-safe access to application configuration settings.
"""

import json
import logging
import threading
from pathlib import Path
from typing import Any, Dict, Optional

# The safe default configuration that guarantees Nomad won't crash on startup if settings.json is missing.
DEFAULT_CONFIG = {
    "app": {
        "name": "Project Nomad",
        "version": "0.1.0",
        "debug": False
    },
    "ai": {
        "model": "models/Qwen3-4B-Q4_K_M.gguf",
        "context_size": 4096,
        "temperature": 0.7,
        "max_tokens": 1024,
        "threads": 4,
        "n_batch": 512
    },
    "memory": {
        "enabled": True,
        "extraction": {
            "enabled": False
        },
        "max_results": 8
    },
    "speech": {
        "stt": {
            "enabled": False,
            "model": ""
        },
        "tts": {
            "enabled": False,
            "voice": ""
        },
        "vad": {
            "end_of_utterance_ms": 2000,
            "end_of_utterance_min_ms": 2000,
            "end_of_utterance_max_ms": 3000,
            "wake_silence_ms": 600,
            "max_utterance_ms": 30000,
            "adaptive_short_utterance_enabled": True,
            "short_utterance_max_speech_ms": 1800,
            "short_utterance_silence_ms": 1200
        }
    },
    "mood": {
        "enabled": True
    },
    "personality": {
        "active": "nomad"
    },
    "logging": {
        "level": "INFO",
        "max_mb": 5,
        "backup_count": 5
    }
}

class ConfigManager:
    """
    Thread-safe configuration manager with nested dot-notation access.
    Paths are resolved relative to the installation directory to ensure USB portability.
    """
    
    def __init__(self, config_path: Optional[str | Path] = None):
        self._lock = threading.RLock()
        self._logger = logging.getLogger("ConfigManager")
        
        # Resolve portable path dynamically: root_dir / config / settings.json
        if config_path:
            self.config_path = Path(config_path).resolve()
        else:
            # __file__ is src/core/config.py, parents[2] is the project_nomad root
            root_dir = Path(__file__).resolve().parent.parent.parent
            self.config_path = root_dir / "config" / "settings.json"
            
        self._config: Dict[str, Any] = {}
        
    def load(self) -> None:
        """
        Load configuration from settings.json.
        If the file is missing, it automatically creates it with safe defaults.
        If the JSON is malformed, it logs an error and raises ValueError.
        """
        with self._lock:
            if not self.config_path.exists():
                self._logger.warning(f"Configuration file missing at {self.config_path}. Creating defaults.")
                self.reset_to_defaults()
                self.save()
                return

            try:
                with open(self.config_path, 'r', encoding='utf-8') as f:
                    self._config = json.load(f)
                self._validate()
            except json.JSONDecodeError as e:
                self._logger.error(f"Malformed JSON in configuration file: {e}")
                raise ValueError(f"Configuration file {self.config_path} contains invalid JSON: {e}")
            except Exception as e:
                self._logger.error(f"Failed to load configuration: {e}")
                raise

    def _validate(self) -> None:
        """
        Internal validation to ensure necessary top-level keys exist.
        Merges missing default sections seamlessly to ensure backward compatibility.
        """
        with self._lock:
            changed = False
            for key, default_val in DEFAULT_CONFIG.items():
                if key not in self._config:
                    self._config[key] = default_val
                    changed = True
            if changed:
                self.save()

    def get(self, key: str, default: Any = None) -> Any:
        """
        Get a configuration value using dot notation (e.g., 'ai.temperature').
        
        Args:
            key (str): The configuration path using dot notation.
            default (Any): The default value to return if the path is not found.
            
        Returns:
            Any: The configured value or the default.
        """
        with self._lock:
            keys = key.split('.')
            val = self._config
            try:
                for k in keys:
                    val = val[k]
                return val
            except (KeyError, TypeError):
                return default

    def set(self, key: str, value: Any) -> None:
        """
        Set a configuration value using dot notation. Creates nested dictionaries if missing.
        
        Args:
            key (str): The configuration path using dot notation.
            value (Any): The value to assign.
        """
        with self._lock:
            keys = key.split('.')
            d = self._config
            # Traverse and create intermediate dicts if they don't exist
            for k in keys[:-1]:
                if k not in d or not isinstance(d[k], dict):
                    d[k] = {}
                d = d[k]
            d[keys[-1]] = value

    def update(self, values: Dict[str, Any]) -> None:
        """
        Update multiple configuration values at once.
        
        Args:
            values (Dict[str, Any]): A dictionary where keys can use dot notation.
        """
        with self._lock:
            for k, v in values.items():
                self.set(k, v)

    def save(self) -> None:
        """
        Save the current configuration state securely to disk.
        Ensures the target directory exists.
        """
        with self._lock:
            self.config_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.config_path, 'w', encoding='utf-8') as f:
                json.dump(self._config, f, indent=4)
            self._logger.info(f"Configuration saved to {self.config_path}")

    def reset_to_defaults(self) -> None:
        """
        Reset the in-memory configuration to system defaults.
        Does not automatically save to disk unless explicitly requested.
        """
        with self._lock:
            # Deep copy defaults safely via JSON serialization
            self._config = json.loads(json.dumps(DEFAULT_CONFIG))


# ==========================================
# Example Usage
# ==========================================
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    # Initialization resolves paths dynamically, making it portable.
    config = ConfigManager()
    
    # Loading creates settings.json gracefully if it's missing.
    config.load()
    
    print("\\n--- Loaded Settings ---")
    print(f"App Name: {config.get('app.name')}")
    print(f"AI Temperature: {config.get('ai.temperature')}")
    print(f"Missing Key Request: {config.get('ai.nonexistent_key', 'FallbackValue')}")
    
    print("\\n--- Updating Settings ---")
    config.set("ai.model", "tinyllama-1.1b-chat")
    config.update({
        "speech.tts.enabled": True,
        "speech.tts.voice": "nomad_default_female"
    })
    
    # Save the updated configuration to disk.
    config.save()
    
    print(f"New AI Model: {config.get('ai.model')}")
    print(f"TTS Enabled: {config.get('speech.tts.enabled')}")

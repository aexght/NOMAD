"""
Logger Module

Responsibility: Operational observability only. Creating, formatting, and routing logs.
Never logs private conversation content, credentials, or raw memory.
"""

import logging
from logging.handlers import RotatingFileHandler
import threading
from pathlib import Path
from typing import Any

class NomadFormatter(logging.Formatter):
    """Custom formatter to cleanly strip internal hierarchy prefix from module names."""
    def __init__(self, fmt: str, base_name: str, **kwargs):
        super().__init__(fmt, **kwargs)
        self.base_name = base_name

    def format(self, record: logging.LogRecord) -> str:
        original_name = record.name
        # Remove 'nomad.' prefix if present so log prints cleanly like 'MemoryManager'
        if record.name.startswith(self.base_name + "."):
            record.name = record.name[len(self.base_name) + 1:]
        elif record.name == self.base_name:
            record.name = "Root"
            
        result = super().format(record)
        record.name = original_name  # Restore to avoid side-effects
        return result

class SafeConsoleHandler(logging.StreamHandler):
    """Console stream handler that coordinates with TerminalObserver via shared console lock."""
    def emit(self, record: logging.LogRecord) -> None:
        try:
            from src.ui.terminal_observer import get_console_lock
            with get_console_lock():
                super().emit(record)
        except Exception:
            super().emit(record)


class LoggerManager:
    """
    Centralized, thread-safe logger infrastructure.
    Singleton behavior via class methods prevents duplicate handler setups.
    """
    _lock = threading.RLock()
    _initialized = False
    _base_name = "nomad"

    @classmethod
    def setup(cls, config_manager: Any) -> None:
        """
        Initialize the logging infrastructure using ConfigManager settings.
        
        Args:
            config_manager: Instance capable of retrieving configuration strings.
        """
        with cls._lock:
            if cls._initialized:
                return
            
            level_str = config_manager.get("logging.level", "INFO").upper()
            max_mb = config_manager.get("logging.max_mb", 5)
            backups = config_manager.get("logging.backup_count", 5)
            
            level = getattr(logging, level_str, logging.INFO)
            
            logger = logging.getLogger(cls._base_name)
            logger.setLevel(level)
            logger.propagate = False  # Prevent double logging into the root Python logger
            
            # Prevent duplicate handlers if re-initialized cleanly
            for handler in logger.handlers[:]:
                logger.removeHandler(handler)
                
            formatter = NomadFormatter(
                fmt='%(asctime)s | %(levelname)s | %(name)s | %(message)s',
                base_name=cls._base_name,
                datefmt='%Y-%m-%d %H:%M:%S'
            )
            
            # 1. Console Handler (thread-safe with TerminalObserver)
            console_handler = SafeConsoleHandler()
            console_handler.setFormatter(formatter)
            console_level_str = config_manager.get("logging.console_level", "")
            if console_level_str:
                console_handler.setLevel(getattr(logging, console_level_str.upper(), logging.WARNING))
            else:
                console_handler.setLevel(logging.DEBUG if level == logging.DEBUG else logging.WARNING)
            logger.addHandler(console_handler)
            
            # 2. File Handler (Rotating)
            try:
                # Portable path to Nomad root
                root_dir = Path(__file__).resolve().parent.parent.parent
                log_dir = root_dir / "logs"
                log_dir.mkdir(parents=True, exist_ok=True)
                
                file_handler = RotatingFileHandler(
                    filename=log_dir / "nomad.log",
                    maxBytes=max_mb * 1024 * 1024,
                    backupCount=backups,
                    encoding='utf-8'
                )
                file_handler.setFormatter(formatter)
                logger.addHandler(file_handler)
                logger.debug("File logging initialized successfully.")
            except Exception as e:
                # Graceful fallback to console only
                logger.warning(f"Failed to initialize file logging (logs directory unavailable?): {e}")
                
            cls._initialized = True

    @classmethod
    def get_logger(cls, name: str) -> logging.Logger:
        """
        Retrieve a module-specific logger.
        
        Args:
            name (str): The module name requesting the logger (e.g., 'MemoryManager').
            
        Returns:
            logging.Logger: A configured logger object attached to the Nomad hierarchy.
        """
        return logging.getLogger(f"{cls._base_name}.{name}")

    @classmethod
    def shutdown(cls) -> None:
        """
        Flush and close all handlers cleanly, ready for safe exit or rotation.
        """
        with cls._lock:
            logger = logging.getLogger(cls._base_name)
            for handler in logger.handlers[:]:
                handler.flush()
                handler.close()
                logger.removeHandler(handler)
            cls._initialized = False

# ==========================================
# Example Usage
# ==========================================
if __name__ == "__main__":
    # Mock a ConfigManager just for the standalone example
    class MockConfig:
        def get(self, key, default):
            settings = {
                "logging.level": "DEBUG",
                "logging.max_mb": 1,
                "logging.backup_count": 2
            }
            return settings.get(key, default)

    # 1. Setup the centralized logger
    config = MockConfig()
    LoggerManager.setup(config)
    
    # 2. Modules retrieve their specific loggers
    mem_logger = LoggerManager.get_logger("MemoryManager")
    mood_logger = LoggerManager.get_logger("MoodEngine")
    
    # 3. Log operational events (Never log sensitive data!)
    mem_logger.info("Memory database initialized securely.")
    mem_logger.debug("Connected to SQLite backend.")
    
    mood_logger.warning("No recent emotional stimulus detected. Applying decay.")
    mood_logger.error("Failed to parse emotional valence string.")
    
    # 4. Clean shutdown
    LoggerManager.shutdown()

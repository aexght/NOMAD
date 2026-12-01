import logging
import tempfile
import threading
import unittest
from unittest.mock import patch, MagicMock
from pathlib import Path

from src.core.config import ConfigManager
from src.core.logger import LoggerManager

class TestLoggerManager(unittest.TestCase):
    
    def setUp(self):
        # Ensure a completely clean slate before each test
        LoggerManager.shutdown()
        
        self.temp_dir = tempfile.TemporaryDirectory()
        self.config_path = Path(self.temp_dir.name) / "settings.json"
        
        # We need a ConfigManager instance to feed into LoggerManager
        self.config = ConfigManager(config_path=self.config_path)
        self.config.load()

    def tearDown(self):
        LoggerManager.shutdown()
        self.temp_dir.cleanup()

    def test_initialization_and_handlers(self):
        """Test standard initialization sets up both file and console handlers."""
        LoggerManager.setup(self.config)
        
        logger = logging.getLogger("nomad")
        self.assertEqual(len(logger.handlers), 2)  # StreamHandler + RotatingFileHandler
        
        # Verify no duplicate handlers are added if setup is called again
        LoggerManager.setup(self.config)
        self.assertEqual(len(logger.handlers), 2)

    def test_log_level_configuration(self):
        """Test that the log level specified in config is appropriately applied."""
        self.config.set("logging.level", "DEBUG")
        LoggerManager.setup(self.config)
            
        logger = logging.getLogger("nomad")
        self.assertEqual(logger.level, logging.DEBUG)

    def test_logger_retrieval(self):
        """Test retrieving child loggers correctly attaches them to the nomad hierarchy."""
        mod_logger = LoggerManager.get_logger("MemoryManager")
        self.assertEqual(mod_logger.name, "nomad.MemoryManager")

    def test_graceful_file_fallback(self):
        """Test that if the logs directory is strictly inaccessible, we fallback to console safely."""
        # Monkey patch Path.mkdir to simulate a completely read-only file system
        with patch("src.core.logger.Path.mkdir", side_effect=PermissionError("Mocked Permission Error")):
            LoggerManager.setup(self.config)
            
            logger = logging.getLogger("nomad")
            # Should gracefully survive and only attach the console handler
            self.assertEqual(len(logger.handlers), 1)
            self.assertIsInstance(logger.handlers[0], logging.StreamHandler)

    def test_thread_safe_initialization(self):
        """Test aggressive multi-threading to ensure single initialization without duplicates."""
        def worker():
            LoggerManager.setup(self.config)
            
        threads = [threading.Thread(target=worker) for _ in range(5)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
            
        logger = logging.getLogger("nomad")
        # Ensure handlers weren't duplicated 5 times
        self.assertTrue(len(logger.handlers) <= 2)

    def test_shutdown_clears_handlers(self):
        """Test that shutting down properly wipes handlers, flushing streams safely."""
        LoggerManager.setup(self.config)
        self.assertTrue(len(logging.getLogger("nomad").handlers) > 0)
        
        LoggerManager.shutdown()
        self.assertEqual(len(logging.getLogger("nomad").handlers), 0)

if __name__ == "__main__":
    unittest.main()

import os
import json
import tempfile
import threading
import unittest
from pathlib import Path

# Import the manager
from src.core.config import ConfigManager, DEFAULT_CONFIG

class TestConfigManager(unittest.TestCase):
    
    def setUp(self):
        # Create a temporary directory and file path for safe isolated testing
        self.temp_dir = tempfile.TemporaryDirectory()
        self.config_path = Path(self.temp_dir.name) / "settings.json"
        self.config = ConfigManager(config_path=self.config_path)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_missing_settings_json_and_defaults(self):
        """Test that loading a non-existent file creates it with defaults."""
        self.assertFalse(self.config_path.exists())
        self.config.load()
        self.assertTrue(self.config_path.exists())
        self.assertEqual(self.config.get("app.name"), "Project Nomad")
        self.assertEqual(self.config.get("ai.context_size"), 4096)

    def test_saving_config(self):
        """Test saving updated configurations explicitly writes to disk."""
        self.config.load()
        self.config.set("memory.max_results", 16)
        self.config.save()
        
        # Verify directly on disk to bypass the in-memory cache
        with open(self.config_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        self.assertEqual(data["memory"]["max_results"], 16)

    def test_updating_values(self):
        """Test the batch update method using dot notation."""
        self.config.load()
        self.config.update({
            "ai.model": "gemma",
            "mood.enabled": False
        })
        self.assertEqual(self.config.get("ai.model"), "gemma")
        self.assertFalse(self.config.get("mood.enabled"))

    def test_nested_dot_notation(self):
        """Test nested access using dot notation strings."""
        self.config.load()
        
        # Test deep access modifications
        self.config.set("speech.stt.model", "whisper-base")
        self.assertEqual(self.config.get("speech.stt.model"), "whisper-base")
        
        # Test retrieval of non-existent keys
        self.assertIsNone(self.config.get("speech.stt.nonexistent"))
        self.assertEqual(self.config.get("invalid.path", "fallback"), "fallback")
        
        # Test implicit dictionary creation for completely new hierarchies
        self.config.set("unknown.deep.nested.value", 42)
        self.assertEqual(self.config.get("unknown.deep.nested.value"), 42)

    def test_invalid_json(self):
        """Test reaction to malformed JSON (should raise ValueError)."""
        self.config_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.config_path, 'w', encoding='utf-8') as f:
            f.write("{ malformed_json: ]")
        
        with self.assertRaises(ValueError):
            self.config.load()

    def test_reset_to_defaults(self):
        """Test that memory can be completely wiped to factory default keys."""
        self.config.load()
        self.config.set("app.name", "Changed Name")
        self.assertEqual(self.config.get("app.name"), "Changed Name")
        
        self.config.reset_to_defaults()
        self.assertEqual(self.config.get("app.name"), "Project Nomad")

    def test_thread_safe_access(self):
        """Test rigorous simultaneous multi-thread reads and writes."""
        self.config.load()
        
        def worker_write():
            for i in range(100):
                self.config.set("ai.temperature", i)
                self.config.set(f"dynamic.key_{i}", True)
                
        def worker_read():
            for i in range(100):
                val = self.config.get("ai.temperature")
                
        threads = []
        for _ in range(5):
            t1 = threading.Thread(target=worker_write)
            t2 = threading.Thread(target=worker_read)
            threads.extend([t1, t2])
            
        for t in threads:
            t.start()
            
        for t in threads:
            t.join()
            
        # Success is determined by lack of crashes, Dictionary size changes, or exception throws
        self.assertIsNotNone(self.config.get("ai.temperature"))
        # Verify dynamic keys were registered safely
        self.assertTrue(self.config.get("dynamic.key_99"))

if __name__ == "__main__":
    unittest.main()

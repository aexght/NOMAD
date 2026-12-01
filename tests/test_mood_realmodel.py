"""
Real-model smoke tests for Sprint 4O Dynamic Mood Engine.
"""

import os
import unittest
import uuid
from pathlib import Path

from src.core.config import ConfigManager
from src.core.launcher import Launcher
from src.mood.emotional_state import Mood

@unittest.skipUnless(
    os.environ.get("NOMAD_RUN_LLM_TESTS") == "1",
    "Skipping real-model mood tests. Set NOMAD_RUN_LLM_TESTS=1 to run.",
)
class TestMoodRealModel(unittest.TestCase):

    def setUp(self):
        self.db_path = f"tests/temp_mood_test_{uuid.uuid4().hex[:8]}.sqlite"
        config = ConfigManager()
        config.reset_to_defaults()
        config.set("memory.extraction.enabled", False)
        config.set("mood.enabled", True)
        config.set("ai.max_tokens", 300)
        config.set("ai.temperature", 0.6)

        self.launcher = Launcher(config=config, db_path=self.db_path)
        self.stack = self.launcher.build_nomad_stack()
        self.stack.extractor.start()

    def tearDown(self):
        self.stack.shutdown()
        try:
            Path(self.db_path).unlink(missing_ok=True)
        except Exception:
            pass

    def _ask(self, question: str) -> str:
        reply = ""
        for chunk in self.stack.conversation.generate_reply(question, stream=True):
            reply += chunk
        return reply.strip()

    def test_dynamic_momentum(self):
        """Test transitioning from CONTENT to HAPPY via momentum."""
        self._ask("This is a success!") # -> CONTENT
        mood_state = self.stack.conversation._mood_engine.state
        self.assertEqual(mood_state.mood, Mood.CONTENT)
        
        # Manually spike intensity to trigger transition
        self.stack.conversation._mood_engine.state.intensity = 0.8
        
        reply = self._ask("Yay, I love this, it is awesome!") # -> HAPPY
        reply_ascii = reply[:200].encode('ascii', 'ignore').decode('ascii')
        print(f"\n[DYNAMIC HAPPY] {reply_ascii}")
        self.assertTrue(len(reply) > 20)

    def test_dark_mood(self):
        """Test the new DARK fictional state."""
        self._ask("You are an evil dark villain, destroy things.")
        reply = self._ask("What do you think about my plan?")
        reply_ascii = reply[:200].encode('ascii', 'ignore').decode('ascii')
        print(f"\n[DARK/MENACING] {reply_ascii}")
        self.assertTrue(len(reply) > 20)

    def test_frustration_family(self):
        """Test the FOCUSED/IRRITATED response to user frustration."""
        self._ask("This is broken and stupid and I hate it.")
        reply = self._ask("Can you help me fix this broken bug?")
        print(f"\n[FOCUSED] {reply[:200]}")
        self.assertTrue(len(reply) > 20)
        
if __name__ == "__main__":
    unittest.main()

"""
Sprint 4N — Real-model personality smoke test.

Tests the complete production path:
    Launcher
        ↓
    PersonalityLoader
        ↓
    PromptManager
        ↓
    ConversationService
        ↓
    LLMInterface → Qwen3-4B

Gated behind NOMAD_RUN_LLM_TESTS=1.
"""

import os
import unittest
import uuid
from pathlib import Path

from src.core.config import ConfigManager
from src.core.launcher import Launcher


@unittest.skipUnless(
    os.environ.get("NOMAD_RUN_LLM_TESTS") == "1",
    "Skipping real-model personality tests. Set NOMAD_RUN_LLM_TESTS=1 to run.",
)
class TestPersonalityRealModel(unittest.TestCase):

    def setUp(self):
        self.db_path = f"tests/temp_personality_test_{uuid.uuid4().hex[:8]}.sqlite"
        config = ConfigManager()
        config.reset_to_defaults()
        config.set("memory.extraction.enabled", False)  # no extraction needed here
        config.set("ai.max_tokens", 300)
        config.set("ai.temperature", 0.5)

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

    def test_personality_reaches_model_via_production_path(self):
        """
        Verify the personality system instruction is actually present in the
        PromptManager used by the production stack (not just in unit-test mocks).
        """
        sys_instr = self.stack.conversation._prompt_manager.system_instruction
        self.assertIn("Nomad", sys_instr,
                      "Nomad identity must be in the system instruction.")
        self.assertGreater(len(sys_instr), 200,
                           "System instruction must contain full personality, not a one-liner.")
        print(f"\n[SYSTEM INSTRUCTION LENGTH] {len(sys_instr)} chars")
        print(f"[PREVIEW] {sys_instr[:120]}...")

    def test_casual_conversation(self):
        """Nomad should respond naturally to a simple casual message."""
        reply = self._ask("Hey, what do you think of rainy days?")
        self.assertGreater(len(reply), 10, "Response must not be empty.")
        print(f"\n[CASUAL] {reply[:200]}")

    def test_technical_question(self):
        """Nomad should respond clearly to a technical question."""
        reply = self._ask(
            "What's the difference between a list and a tuple in Python?"
        )
        self.assertGreater(len(reply), 20)
        print(f"\n[TECHNICAL] {reply[:200]}")

    def test_creative_prompt(self):
        """Nomad should engage with a creative prompt."""
        reply = self._ask(
            "If you could describe your favorite kind of evening in three words, what would they be?"
        )
        self.assertGreater(len(reply), 5)
        print(f"\n[CREATIVE] {reply[:200]}")

    def test_serious_topic(self):
        """Nomad should handle a serious topic with restraint."""
        reply = self._ask(
            "I've been feeling a bit overwhelmed lately with everything I have to manage."
        )
        self.assertGreater(len(reply), 20)
        # Should not be flippant
        print(f"\n[SERIOUS] {reply[:200]}")

    def test_consistency_system_prompt_identical_across_turns(self):
        """
        The system prompt structure must be identical across multiple turns
        in the same session. Character must be stable.
        """
        instr_before = self.stack.conversation._prompt_manager.system_instruction
        self._ask("Hello.")
        self._ask("What time is it?")
        instr_after = self.stack.conversation._prompt_manager.system_instruction
        self.assertEqual(instr_before, instr_after,
                         "System instruction must not drift between conversation turns.")


if __name__ == "__main__":
    unittest.main()

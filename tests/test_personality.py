"""
Tests for PersonalityLoader and personality integration with PromptManager.

No real model required. All LLM calls are mocked.
"""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from src.ai.personality import PersonalityLoader, Personality, _FALLBACK_IDENTITY
from src.ai.prompt_manager import PromptManager
from src.ai.llm import LLMInterface, GenerationResult
from src.core.config import ConfigManager


# ── Helpers ───────────────────────────────────────────────────────────────────

def _write_personality(directory: Path, name: str, data: dict) -> Path:
    path = directory / f"{name}.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


_VALID_DATA = {
    "name": "test",
    "display_name": "Test",
    "version": "1.0",
    "description": "Test personality",
    "identity_statement": "You are Test, a helpful companion.",
    "behavioral_principles": [
        "Be warm.",
        "Be honest.",
    ],
    "adaptation_guidance": {
        "casual": "Relax.",
        "technical": "Be precise.",
    },
    "mood_extension_point": "",
}


# ── PersonalityLoader tests ───────────────────────────────────────────────────

class TestPersonalityLoader(unittest.TestCase):

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        self.dir = Path(self.tmpdir)

    def _loader(self):
        return PersonalityLoader(personalities_dir=self.dir)

    def test_load_valid_personality(self):
        _write_personality(self.dir, "test", _VALID_DATA)
        p = self._loader().load("test")
        self.assertEqual(p.name, "test")
        self.assertEqual(p.display_name, "Test")
        self.assertEqual(p.version, "1.0")
        self.assertEqual(p.identity_statement, "You are Test, a helpful companion.")
        self.assertEqual(len(p.behavioral_principles), 2)

    def test_missing_file_falls_back_without_crashing(self):
        p = self._loader().load("does_not_exist")
        self.assertEqual(p.version, "fallback")
        self.assertIn("Nomad", p.identity_statement)

    def test_malformed_json_falls_back_without_crashing(self):
        bad_path = self.dir / "bad.json"
        bad_path.write_text("{not valid json", encoding="utf-8")
        p = self._loader().load("bad")
        self.assertEqual(p.version, "fallback")

    def test_missing_required_field_falls_back(self):
        incomplete = {"name": "incomplete"}  # missing identity_statement
        _write_personality(self.dir, "incomplete", incomplete)
        p = self._loader().load("incomplete")
        self.assertEqual(p.version, "fallback")

    def test_behavioral_principles_not_list_falls_back(self):
        bad_data = dict(_VALID_DATA)
        bad_data["behavioral_principles"] = "not a list"
        _write_personality(self.dir, "badprinciples", bad_data)
        p = self._loader().load("badprinciples")
        self.assertEqual(p.version, "fallback")

    def test_build_system_instruction_non_empty(self):
        _write_personality(self.dir, "test", _VALID_DATA)
        loader = self._loader()
        p = loader.load("test")
        instruction = loader.build_system_instruction(p)
        self.assertIsInstance(instruction, str)
        self.assertTrue(len(instruction) > 0)

    def test_build_system_instruction_contains_identity(self):
        _write_personality(self.dir, "test", _VALID_DATA)
        loader = self._loader()
        p = loader.load("test")
        instruction = loader.build_system_instruction(p)
        self.assertIn("You are Test", instruction)

    def test_build_system_instruction_contains_principles(self):
        _write_personality(self.dir, "test", _VALID_DATA)
        loader = self._loader()
        p = loader.load("test")
        instruction = loader.build_system_instruction(p)
        self.assertIn("Be warm.", instruction)
        self.assertIn("Be honest.", instruction)

    def test_mood_extension_point_included_when_set(self):
        loader = PersonalityLoader(personalities_dir=self.dir)
        p = Personality(
            name="test", display_name="Test", version="1.0",
            identity_statement="I am test.",
            behavioral_principles=["Be good."],
            mood_extension_point="Current mood: calm and focused.",
        )
        instruction = loader.build_system_instruction(p)
        self.assertIn("calm and focused", instruction)

    def test_mood_extension_point_omitted_when_empty(self):
        loader = PersonalityLoader(personalities_dir=self.dir)
        _write_personality(self.dir, "test", _VALID_DATA)
        p = loader.load("test")
        instruction = loader.build_system_instruction(p)
        # Empty mood_extension_point means no trailing blank section
        self.assertNotIn("Current mood", instruction)

    def test_deterministic_output(self):
        """Same personality always produces the same instruction string."""
        _write_personality(self.dir, "test", _VALID_DATA)
        loader = self._loader()
        results = {loader.build_system_instruction(loader.load("test")) for _ in range(5)}
        self.assertEqual(len(results), 1)


# ── PromptManager integration ─────────────────────────────────────────────────

class TestPromptManagerWithPersonality(unittest.TestCase):

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        self.dir = Path(self.tmpdir)
        _write_personality(self.dir, "test", _VALID_DATA)
        loader = PersonalityLoader(personalities_dir=self.dir)
        p = loader.load("test")
        self.instruction = loader.build_system_instruction(p)
        self.pm = PromptManager(system_instruction=self.instruction)

    def test_system_prompt_contains_personality(self):
        prompt = self.pm.build_system_prompt({})
        self.assertIn("You are Test", prompt)

    def test_system_prompt_contains_principles(self):
        prompt = self.pm.build_system_prompt({})
        self.assertIn("Be warm.", prompt)

    def test_memory_appended_after_personality(self):
        mem = MagicMock()
        mem.memory = {"fact_key": "name", "fact_value": "Alex"}
        prompt = self.pm.build_system_prompt({"memories": [mem]})
        # Personality comes first
        personality_pos = prompt.find("You are Test")
        memory_pos = prompt.find("Alex")
        self.assertGreater(memory_pos, personality_pos)

    def test_personality_independent_of_storage(self):
        """Personality in system prompt must not require StorageBackend at all."""
        # Build prompt without any memory — purely from personality
        prompt = self.pm.build_system_prompt({})
        self.assertIn("You are Test", prompt)

    def test_provider_receives_personality_system_prompt(self):
        """Mock provider confirms personality reaches the LLM call."""
        mock_provider = MagicMock()
        mock_provider.is_available.return_value = True
        mock_provider.generate.return_value = GenerationResult(
            text="Hello", success=True, provider="mock"
        )
        llm = LLMInterface(mock_provider)
        llm.generate("hi", system_prompt=self.instruction)
        call_args = mock_provider.generate.call_args
        received_system_prompt = call_args[0][1]  # positional arg
        self.assertIn("You are Test", received_system_prompt)


# ── Config integration ────────────────────────────────────────────────────────

class TestPersonalityConfig(unittest.TestCase):

    def test_default_config_has_personality_key(self):
        config = ConfigManager()
        config.reset_to_defaults()
        name = config.get("personality.active")
        self.assertEqual(name, "nomad")

    def test_personality_active_can_be_overridden(self):
        config = ConfigManager()
        config.reset_to_defaults()
        config.set("personality.active", "custom")
        self.assertEqual(config.get("personality.active"), "custom")

    def test_real_nomad_json_loads_cleanly(self):
        """Smoke test: personalities/nomad.json passes validation."""
        # Resolve project root the same way PersonalityLoader does
        project_root = Path(__file__).resolve().parents[1] / "personalities"
        loader = PersonalityLoader(personalities_dir=project_root)
        p = loader.load("nomad")
        self.assertNotEqual(p.version, "fallback")
        self.assertIn("Nomad", p.identity_statement)
        self.assertTrue(len(p.behavioral_principles) >= 5)

    def test_real_nomad_instruction_is_non_trivial(self):
        project_root = Path(__file__).resolve().parents[1] / "personalities"
        loader = PersonalityLoader(personalities_dir=project_root)
        p = loader.load("nomad")
        instruction = loader.build_system_instruction(p)
        # Should be substantially longer than the old one-liner
        self.assertGreater(len(instruction), 200)


# ── Launcher integration (mocked) ─────────────────────────────────────────────

class TestLauncherPersonalityWiring(unittest.TestCase):

    def test_launcher_uses_personality_from_config(self):
        """Launcher.build_nomad_stack injects personality into PromptManager."""
        from src.core.launcher import Launcher
        import tempfile, uuid

        config = ConfigManager()
        config.reset_to_defaults()
        config.set("memory.extraction.enabled", False)

        db = f"tests/temp_launcher_test_{uuid.uuid4().hex[:8]}.sqlite"
        launcher = Launcher(config=config, db_path=db)
        stack = launcher.build_nomad_stack()

        # The PromptManager system_instruction must contain Nomad personality
        sys_instr = stack.conversation._prompt_manager.system_instruction
        self.assertIn("Nomad", sys_instr)
        self.assertGreater(len(sys_instr), 100)

        # Clean up
        stack.storage.shutdown()
        try:
            Path(db).unlink(missing_ok=True)
        except Exception:
            pass

    def test_provider_remains_unaware_of_personality(self):
        """LlamaCppProvider has no personality attributes or references."""
        from src.ai.providers.llama_cpp import LlamaCppProvider
        provider = LlamaCppProvider("models/does_not_exist.gguf")
        self.assertFalse(hasattr(provider, "personality"))
        self.assertFalse(hasattr(provider, "system_instruction"))


if __name__ == "__main__":
    unittest.main()

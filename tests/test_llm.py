"""
Tests for LLM Interface and MockLLMProvider.

No real model required. All scenarios use the MockLLMProvider.
"""

import unittest
from typing import Optional

from src.ai.llm import (
    LLMInterface,
    LLMProvider,
    GenerationOptions,
    GenerationResult,
)
from src.ai.providers.llama_cpp import LlamaCppProvider


# ── Shared mock provider ──────────────────────────────────────────────────────

class MockLLMProvider(LLMProvider):
    """Configurable test double for LLMProvider."""

    def __init__(
        self,
        response_text: str = '{"worth_remembering": false, "reasoning": "test", "memories": []}',
        available: bool = True,
        raise_on_generate: Optional[Exception] = None,
    ):
        self._response = response_text
        self._available = available
        self._raise = raise_on_generate
        self.calls: list[dict] = []

    def is_available(self) -> bool:
        return self._available

    def generate(
        self,
        prompt: str,
        system_prompt: str = "",
        options: Optional[GenerationOptions] = None,
    ) -> GenerationResult:
        self.calls.append({"prompt": prompt, "system_prompt": system_prompt})
        if self._raise:
            raise self._raise
        return GenerationResult(
            text=self._response, success=True,
            tokens_generated=10, provider="mock"
        )
        
    def generate_stream(
        self,
        prompt: str,
        system_prompt: str = "",
        options: Optional[GenerationOptions] = None,
    ):
        self.calls.append({"prompt": prompt, "system_prompt": system_prompt})
        if self._raise:
            raise self._raise
        yield self._response
        
    def shutdown(self) -> None:
        pass


# ── Interface tests ───────────────────────────────────────────────────────────

class TestLLMInterface(unittest.TestCase):

    def _make(self, **kwargs) -> LLMInterface:
        return LLMInterface(MockLLMProvider(**kwargs))

    def test_is_available_delegates_to_provider(self):
        self.assertTrue(self._make(available=True).is_available())
        self.assertFalse(self._make(available=False).is_available())

    def test_generate_returns_result(self):
        iface = self._make(response_text="hello")
        res = iface.generate("test prompt")
        self.assertTrue(res.success)
        self.assertEqual(res.text, "hello")

    def test_unavailable_provider_returns_error_result(self):
        iface = self._make(available=False)
        res = iface.generate("test")
        self.assertFalse(res.success)
        self.assertIn("unavailable", res.error.lower())

    def test_provider_exception_returns_error_result(self):
        iface = self._make(raise_on_generate=RuntimeError("boom"))
        res = iface.generate("test")
        self.assertFalse(res.success)
        self.assertIn("boom", res.error)

    def test_system_prompt_forwarded_to_provider(self):
        provider = MockLLMProvider()
        iface = LLMInterface(provider)
        iface.generate("hello", system_prompt="be concise")
        self.assertEqual(provider.calls[-1]["system_prompt"], "be concise")

    def test_generation_options_accepted(self):
        iface = self._make()
        opts = GenerationOptions(temperature=0.0, max_tokens=512)
        res = iface.generate("test", options=opts)
        self.assertTrue(res.success)


# ── LlamaCppProvider unit tests (no real model) ───────────────────────────────

class TestLlamaCppProvider(unittest.TestCase):

    def test_unavailable_when_model_missing(self):
        provider = LlamaCppProvider("models/definitely_does_not_exist.gguf")
        self.assertFalse(provider.is_available())

    def test_generate_returns_error_when_unavailable(self):
        provider = LlamaCppProvider("models/does_not_exist.gguf")
        res = provider.generate("hello")
        self.assertFalse(res.success)
        self.assertEqual(res.provider, "llama_cpp")
        
    def test_stream_returns_error_when_unavailable(self):
        provider = LlamaCppProvider("models/does_not_exist.gguf")
        chunks = list(provider.generate_stream("hello"))
        self.assertEqual(len(chunks), 1)
        self.assertIn("unavailable", chunks[0].lower())

    def test_shutdown_clears_llm(self):
        provider = LlamaCppProvider("models/does_not_exist.gguf")
        provider._llm = "fake_model" # simulate loaded
        provider.shutdown()
        self.assertIsNone(provider._llm)

    def test_model_path_resolves_relative_to_project_root(self):
        provider = LlamaCppProvider("models/test.gguf")
        # Path must be absolute and end correctly (USB-portable, no hardcoded drive)
        self.assertTrue(provider._model_path.is_absolute())
        self.assertTrue(str(provider._model_path).endswith("test.gguf"))

    def test_discover_models_returns_empty_list_for_nonexistent_dir(self):
        results = LlamaCppProvider.discover_models("/nonexistent/path/xyz")
        self.assertEqual(results, [])


if __name__ == "__main__":
    unittest.main()

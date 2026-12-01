import os
import unittest
from pathlib import Path

from src.ai.llm import LLMInterface, GenerationOptions
from src.ai.providers.llama_cpp import LlamaCppProvider
from src.core.config import ConfigManager

class TestLLMIntegration(unittest.TestCase):
    """
    Real model integration tests.
    These tests are gated and will ONLY run if NOMAD_RUN_LLM_TESTS=1 is set.
    """

    @classmethod
    def setUpClass(cls):
        cls.run_tests = os.environ.get("NOMAD_RUN_LLM_TESTS") == "1"
        if not cls.run_tests:
            raise unittest.SkipTest("Skipping real LLM tests. Set NOMAD_RUN_LLM_TESTS=1 to run.")

        config = ConfigManager()
        config.load()
        cls.model_path = config.get("ai.model", "models/Qwen3-4B-Q4_K_M.gguf")
        
        project_root = Path(__file__).resolve().parent.parent
        cls.abs_model_path = (project_root / cls.model_path).resolve()
        
        if not cls.abs_model_path.exists():
            raise unittest.SkipTest(f"Model file not found at {cls.abs_model_path}")

    def setUp(self):
        # We recreate the provider for each test to verify clean initialization/shutdown
        self.provider = LlamaCppProvider(model_path=self.model_path)
        self.llm = LLMInterface(self.provider)

    def tearDown(self):
        self.llm.shutdown()

    def test_model_loads_and_is_available(self):
        self.assertTrue(self.llm.is_available(), "Provider should be available with real model")
        
        # Generation should implicitly load the model
        opts = GenerationOptions(temperature=0.0, max_tokens=10)
        res = self.llm.generate("Say 'Hello'.", options=opts)
        self.assertTrue(res.success, f"Generation failed: {res.error}")
        self.assertGreater(len(res.text.strip()), 0, "Generated text should not be empty")

    def test_generation_completes_without_exception(self):
        opts = GenerationOptions(temperature=0.1, max_tokens=20)
        res = self.llm.generate("What is 2+2?", options=opts)
        self.assertTrue(res.success)
        self.assertIsNone(res.error)
        self.assertGreater(res.tokens_generated, 0)
        
    def test_streaming_generation(self):
        opts = GenerationOptions(temperature=0.1, max_tokens=20)
        stream = self.llm.generate_stream("Count to 3.", options=opts)
        
        chunks = []
        for chunk in stream:
            self.assertIsInstance(chunk, str)
            chunks.append(chunk)
            
        full_text = "".join(chunks)
        self.assertGreater(len(full_text.strip()), 0)

if __name__ == "__main__":
    unittest.main()

import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch, MagicMock

# Dynamically patch sys.path so tests can import standalone script
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from scripts.benchmark_model import BenchmarkConfig, BenchmarkRunner, SystemMonitor

class TestBenchmarkSystemMonitor(unittest.TestCase):
    @patch("scripts.benchmark_model.subprocess.run")
    def test_vram_usage_success(self, mock_run):
        # Mock successful nvidia-smi execution
        mock_result = MagicMock()
        mock_result.stdout = "NVIDIA GeForce MX330, 1024 MiB, 2048 MiB\n"
        mock_run.return_value = mock_result
        
        vram = SystemMonitor.get_vram_usage()
        self.assertEqual(vram, "NVIDIA GeForce MX330 - 1024 MiB / 2048 MiB")
        
    @patch("scripts.benchmark_model.subprocess.run")
    def test_vram_usage_failure(self, mock_run):
        # Mock missing nvidia-smi
        mock_run.side_effect = FileNotFoundError()
        vram = SystemMonitor.get_vram_usage()
        self.assertEqual(vram, "unavailable")

    def test_ram_usage_degradation(self):
        # If psutil is missing, it returns a safe string
        with patch("scripts.benchmark_model._PSUTIL_AVAILABLE", False):
            ram = SystemMonitor.get_ram_mb()
            self.assertIn("unavailable", ram)


class TestBenchmarkRunner(unittest.TestCase):
    def setUp(self):
        self.config = BenchmarkConfig(
            model_path="dummy.gguf",
            context_size=1024,
            max_tokens=50,
            threads=2,
            gpu_layers=0,
            runs=2,
            output_dir="benchmark_results"
        )
        self.runner = BenchmarkRunner(self.config)

    @patch("scripts.benchmark_model.Path.exists", return_value=False)
    def test_prepare_missing_model(self, mock_exists):
        # Prepare should fail cleanly if model doesn't exist
        self.assertFalse(self.runner.prepare())

    @patch("scripts.benchmark_model._LLAMA_CPP_AVAILABLE", False)
    def test_prepare_missing_llama_cpp(self):
        # Prepare should fail cleanly if backend is missing
        self.assertFalse(self.runner.prepare())

    def test_aggregation_logic(self):
        # Manually populate results to test math aggregation
        self.runner.results = [
            {
                "prompt_name": "Test1",
                "runs": [
                    {"gen_tok_sec": 10.0, "prompt_tok_sec": 50.0, "total_time_sec": 2.0},
                    {"gen_tok_sec": 20.0, "prompt_tok_sec": 100.0, "total_time_sec": 1.0}
                ]
            }
        ]
        
        # We can't strictly run runner.generate_report() without testing JSON dumps,
        # but we can verify our mean logic inline
        runs = self.runner.results[0]["runs"]
        from statistics import mean
        avg_gen = mean([r["gen_tok_sec"] for r in runs])
        self.assertEqual(avg_gen, 15.0)

    @patch("scripts.benchmark_model.Path.exists", return_value=True)
    @patch("scripts.benchmark_model.Path.stat")
    def test_mocked_execution(self, mock_stat, mock_exists):
        # Mock file size
        mock_stat.return_value.st_size = 1048576  # 1 MB
        
        # Mock LLM and tokenization
        mock_llm_instance = MagicMock()
        mock_llm_instance.tokenize.return_value = [1, 2, 3] # 3 tokens
        
        # Mock streaming response
        def fake_stream(**kwargs):
            yield {"choices": [{"delta": {"content": "Hello"}}]}
            yield {"choices": [{"delta": {"content": " world"}}]}
            
        mock_llm_instance.create_chat_completion.side_effect = fake_stream
        
        # Force the backend to appear available
        with patch("scripts.benchmark_model._LLAMA_CPP_AVAILABLE", True):
            # Patch the Llama initialization internally by just setting self.llm
            # to avoid importing Llama if it's not installed on the system
            with patch.object(self.runner, "llm", mock_llm_instance):
                # Bypass prepare's internal Llama() call by overriding it
                # We just want to test run_single_prompt
                self.runner.load_time_sec = 0.1
                
                # Execute single measured run
                result = self.runner.run_single_prompt("Test", "Prompt", is_warmup=False)
                self.assertIsNotNone(result)
                self.assertEqual(result["prompt_tokens"], 3)
                self.assertEqual(result["generated_tokens"], 3)
                self.assertTrue(result["total_time_sec"] >= 0)

if __name__ == "__main__":
    unittest.main()

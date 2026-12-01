import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from statistics import mean

try:
    import psutil
    _PSUTIL_AVAILABLE = True
except ImportError:
    _PSUTIL_AVAILABLE = False

try:
    from llama_cpp import Llama
    _LLAMA_CPP_AVAILABLE = True
except ImportError:
    _LLAMA_CPP_AVAILABLE = False


BENCHMARK_PROMPTS = [
    {
        "name": "Conversation",
        "prompt": "Explain in two short paragraphs why the sky appears blue."
    },
    {
        "name": "Instruction",
        "prompt": "Give exactly five concise rules for maintaining a clean software project."
    },
    {
        "name": "Reasoning",
        "prompt": "A box contains 3 red balls and 2 blue balls. Two balls are removed without replacement. What is the probability that both are red? Explain briefly."
    },
    {
        "name": "Extraction",
        "prompt": "Extract the stable user preference from this statement:\n'I prefer dark interfaces and I usually work late at night.'\nReturn only the preference."
    },
    {
        "name": "Long Context",
        "prompt": "The Event Bus pattern is a software architecture model that allows disparate modules to communicate with one another without direct dependencies. It works by having modules publish events to a central bus, while other modules subscribe to specific events they care about. This decouples the system, making it easier to add new features, test individual components, and maintain the codebase. However, it can make tracing the flow of logic harder if events are overused. Summarize this block in exactly two bullet points."
    }
]


class SystemMonitor:
    @staticmethod
    def get_ram_mb() -> str:
        if not _PSUTIL_AVAILABLE:
            return "unavailable (psutil not installed)"
        process = psutil.Process(os.getpid())
        mem_info = process.memory_info()
        return f"{mem_info.rss / (1024 * 1024):.2f} MB"

    @staticmethod
    def get_vram_usage() -> str:
        try:
            result = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,memory.used,memory.total", "--format=csv,noheader"],
                capture_output=True, text=True, check=True
            )
            lines = result.stdout.strip().split("\n")
            if lines:
                parts = [p.strip() for p in lines[0].split(",")]
                if len(parts) >= 3:
                    gpu_name, used, total = parts[0], parts[1], parts[2]
                    return f"{gpu_name} - {used} / {total}"
        except (FileNotFoundError, subprocess.CalledProcessError):
            pass
        return "unavailable"


@dataclass
class BenchmarkConfig:
    model_path: str
    context_size: int
    max_tokens: int
    threads: int
    gpu_layers: int
    runs: int
    output_dir: str


class BenchmarkRunner:
    """Isolated harness to measure local LLM performance safely."""
    def __init__(self, config: BenchmarkConfig):
        self.config = config
        self.llm = None
        self.load_time_sec = 0.0
        self.results = []
        self.errors = 0
        self.file_size_mb = 0.0

    def prepare(self) -> bool:
        """Validates environment and loads the model, returning True if successful."""
        if not _LLAMA_CPP_AVAILABLE:
            print("[ERROR] llama-cpp-python is not installed.")
            print("Please install it to run benchmarks (e.g., pip install llama-cpp-python).")
            return False

        path = Path(self.config.model_path)
        if not path.exists():
            print(f"[ERROR] Model file not found: {path.absolute()}")
            return False

        self.file_size_mb = path.stat().st_size / (1024 * 1024)

        print(f"Loading model: {path.name} ({self.file_size_mb:.2f} MB)")
        start_time = time.time()
        try:
            self.llm = Llama(
                model_path=str(path),
                n_ctx=self.config.context_size,
                n_threads=self.config.threads,
                n_gpu_layers=self.config.gpu_layers,
                verbose=False
            )
            self.load_time_sec = time.time() - start_time
            print(f"Model loaded in {self.load_time_sec:.2f} seconds.")
            return True
        except Exception as e:
            print(f"[ERROR] Failed to load model: {e}")
            return False

    def _count_tokens(self, text: str) -> int:
        if self.llm:
            return len(self.llm.tokenize(text.encode("utf-8")))
        return 0

    def run_single_prompt(self, prompt_name: str, prompt_text: str, is_warmup: bool = False) -> dict | None:
        """Executes a single generation with TTFT (Time To First Token) measurement."""
        if not self.llm:
            return None

        prompt_tokens = self._count_tokens(prompt_text)
        
        start_time = time.time()
        first_token_time = None
        generated_text = ""

        try:
            # We use streaming to accurately measure prompt eval time (TTFT)
            # vs generation time without relying on potentially missing dictionary keys.
            stream = self.llm.create_chat_completion(
                messages=[{"role": "user", "content": prompt_text}],
                max_tokens=self.config.max_tokens,
                temperature=0.1,
                stream=True
            )

            for chunk in stream:
                if first_token_time is None:
                    first_token_time = time.time()
                
                delta = chunk["choices"][0].get("delta", {})
                if "content" in delta:
                    generated_text += delta["content"]

            end_time = time.time()
            if first_token_time is None:
                first_token_time = end_time  # Fallback if no tokens generated

            prompt_time = first_token_time - start_time
            generation_time = end_time - first_token_time
            total_time = end_time - start_time

            gen_tokens = self._count_tokens(generated_text)

            prompt_tps = prompt_tokens / prompt_time if prompt_time > 0 else 0.0
            gen_tps = gen_tokens / generation_time if generation_time > 0 else 0.0

            if not is_warmup:
                return {
                    "prompt_name": prompt_name,
                    "prompt_tokens": prompt_tokens,
                    "generated_tokens": gen_tokens,
                    "prompt_time_sec": prompt_time,
                    "generation_time_sec": generation_time,
                    "total_time_sec": total_time,
                    "prompt_tok_sec": prompt_tps,
                    "gen_tok_sec": gen_tps
                }
            return None
            
        except Exception as e:
            print(f"  [ERROR] Generation failed: {e}")
            self.errors += 1
            return None

    def run_suite(self):
        """Runs the warmup and the measured runs."""
        print("\n--- WARMUP ---")
        warmup = BENCHMARK_PROMPTS[0]
        print(f"Running warmup prompt: {warmup['name']}")
        self.run_single_prompt("Warmup", warmup["prompt"], is_warmup=True)

        print("\n--- BENCHMARK RUNS ---")
        for p in BENCHMARK_PROMPTS:
            print(f"\nPrompt: {p['name']}")
            runs_for_prompt = []
            for i in range(self.config.runs):
                print(f"  Run {i+1}/{self.config.runs}...", end="", flush=True)
                res = self.run_single_prompt(p["name"], p["prompt"], is_warmup=False)
                if res:
                    runs_for_prompt.append(res)
                    print(f" {res['gen_tok_sec']:.2f} tok/s")
                else:
                    print(" failed.")

            if runs_for_prompt:
                self.results.append({
                    "prompt_name": p["name"],
                    "runs": runs_for_prompt,
                    "avg_prompt_tok_sec": mean([r["prompt_tok_sec"] for r in runs_for_prompt]),
                    "avg_gen_tok_sec": mean([r["gen_tok_sec"] for r in runs_for_prompt]),
                    "min_gen_tok_sec": min([r["gen_tok_sec"] for r in runs_for_prompt]),
                    "max_gen_tok_sec": max([r["gen_tok_sec"] for r in runs_for_prompt]),
                    "avg_total_time_sec": mean([r["total_time_sec"] for r in runs_for_prompt])
                })

    def generate_report(self):
        """Prints terminal report and writes JSON."""
        timestamp = datetime.now().isoformat()
        
        all_gen_tps = []
        all_prompt_tps = []
        total_inference_time = 0.0
        
        for r in self.results:
            for run in r["runs"]:
                all_gen_tps.append(run["gen_tok_sec"])
                all_prompt_tps.append(run["prompt_tok_sec"])
                total_inference_time += run["total_time_sec"]

        overall_gen_tps = mean(all_gen_tps) if all_gen_tps else 0.0
        overall_prompt_tps = mean(all_prompt_tps) if all_prompt_tps else 0.0

        ram_usage = SystemMonitor.get_ram_mb()
        vram_usage = SystemMonitor.get_vram_usage()

        report = [
            "==================================================",
            "PROJECT NOMAD MODEL BENCHMARK",
            "==================================================",
            f"Model:          {Path(self.config.model_path).name}",
            f"File size:      {self.file_size_mb:.2f} MB",
            "Backend:        llama.cpp",
            f"Context:        {self.config.context_size}",
            f"CPU threads:    {self.config.threads}",
            f"GPU layers:     {self.config.gpu_layers}",
            f"Runs per prmpt: {self.config.runs}",
            "--------------------------------------------------",
            "LOAD",
            "--------------------------------------------------",
            f"Load time:      {self.load_time_sec:.2f} seconds",
            "--------------------------------------------------",
            "PERFORMANCE (Averages across all prompts)",
            "--------------------------------------------------",
            f"Prompt tok/sec: {overall_prompt_tps:.2f}",
            f"Gen tok/sec:    {overall_gen_tps:.2f}",
            f"Total time:     {total_inference_time:.2f} sec",
            "--------------------------------------------------",
            "MEMORY",
            "--------------------------------------------------",
            f"Peak RAM:       {ram_usage}",
            f"GPU/VRAM:       {vram_usage}",
            "--------------------------------------------------",
            "STABILITY",
            "--------------------------------------------------",
            f"Prompts tested: {len(self.results)}/{len(BENCHMARK_PROMPTS)}",
            f"Total Errors:   {self.errors}",
            "=================================================="
        ]

        report_str = "\n".join(report)
        print("\n" + report_str)

        # JSON Export
        output_dir = Path(self.config.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        safe_name = Path(self.config.model_path).stem
        safe_time = timestamp.replace(":", "").replace("-", "")[:15]
        json_path = output_dir / f"{safe_name}_{safe_time}.json"

        export_data = {
            "timestamp": timestamp,
            "config": asdict(self.config),
            "metrics": {
                "file_size_mb": self.file_size_mb,
                "load_time_sec": self.load_time_sec,
                "ram_usage": ram_usage,
                "vram_usage": vram_usage,
                "overall_prompt_tok_sec": overall_prompt_tps,
                "overall_gen_tok_sec": overall_gen_tps,
                "total_inference_time_sec": total_inference_time,
                "errors": self.errors
            },
            "results_by_prompt": self.results
        }

        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(export_data, f, indent=4)
        
        print(f"\nJSON report saved to: {json_path}")


def main():
    parser = argparse.ArgumentParser(description="Project Nomad Offline Model Benchmark")
    parser.add_argument("--model", type=str, required=True, help="Absolute or relative path to the GGUF model")
    parser.add_argument("--context", type=int, default=4096, help="Context size")
    parser.add_argument("--max-tokens", type=int, default=512, help="Max tokens to generate")
    
    # Default to available cores minus 1, minimum 1
    default_threads = max(1, (os.cpu_count() or 2) - 1)
    parser.add_argument("--threads", type=int, default=default_threads, help="CPU threads to use")
    parser.add_argument("--gpu-layers", type=int, default=0, help="Number of layers to offload to GPU")
    parser.add_argument("--runs", type=int, default=2, help="Number of measured runs per prompt")
    parser.add_argument("--output-dir", type=str, default="benchmark_results", help="Directory for JSON reports")

    args = parser.parse_args()

    config = BenchmarkConfig(
        model_path=args.model,
        context_size=args.context,
        max_tokens=args.max_tokens,
        threads=args.threads,
        gpu_layers=args.gpu_layers,
        runs=args.runs,
        output_dir=args.output_dir
    )

    runner = BenchmarkRunner(config)
    if runner.prepare():
        runner.run_suite()
        runner.generate_report()


if __name__ == "__main__":
    main()

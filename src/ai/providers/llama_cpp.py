"""
llama.cpp Provider

Responsibility: Drives local GGUF models via the llama-cpp-python package.
Falls back gracefully when the package or model is absent.
"""

import logging
import time
from pathlib import Path
from typing import Optional

from src.ai.llm import LLMProvider, GenerationOptions, GenerationResult

logger = logging.getLogger("nomad.LlamaCppProvider")

# Guard: import llama_cpp lazily so the app works even without it installed
try:
    import sys
    import ctypes
    import llama_cpp
    from llama_cpp import Llama as _Llama           # type: ignore
    _LLAMA_CPP_AVAILABLE = True

    # Windows console protection:
    # When verbose=False, llama-cpp-python invokes its internal `suppress_stdout_stderr`,
    # which uses os.dup2 on file descriptors 1 and 2. On Windows, manipulating fd 1
    # invalidates Python's _WindowsConsoleIO cached handle in concurrent threads,
    # causing subsequent console writes to crash with OSError: [WinError 1] Incorrect function.
    # To fix this safely:
    # 1. Mute C-level llama.cpp logs cleanly using the official C log callback.
    # 2. Disable llama-cpp's os.dup2 redirector on Windows.
    if sys.platform == "win32":
        try:
            @llama_cpp.llama_log_callback
            def _null_log_callback(level, text, user_data):
                pass
            _log_cb_ref = _null_log_callback  # keep reference alive
            llama_cpp.llama_log_set(_log_cb_ref, ctypes.c_void_p())
        except Exception as _log_err:
            logger.debug(f"Could not register null llama_log_callback: {_log_err}")

        class _NoOpSuppress:
            def __init__(self, disable=True): pass
            def __enter__(self): return self
            def __exit__(self, *args): pass

        if hasattr(llama_cpp, "_utils"):
            llama_cpp._utils.suppress_stdout_stderr = _NoOpSuppress
        if hasattr(llama_cpp, "_internals"):
            llama_cpp._internals.suppress_stdout_stderr = _NoOpSuppress
except ImportError:
    _Llama = None
    _LLAMA_CPP_AVAILABLE = False


class LlamaCppProvider(LLMProvider):
    """
    Inference provider backed by llama-cpp-python (GGUF models, CPU / GPU).

    Model path is resolved relative to the project root to guarantee USB portability.
    Never hardcode a drive letter or an absolute path outside of this class.
    """

    def __init__(self, model_path: str | Path, options: Optional[GenerationOptions] = None):
        """
        Args:
            model_path: Path to a .gguf file, relative to project root or absolute.
            options:    Default generation settings; can be overridden per call.
        """
        self._default_options = options or GenerationOptions()
        self._model_path = self._resolve_model_path(model_path)
        self._llm = None   # Loaded lazily on first generate()
        self._load_error: Optional[str] = None
        import threading
        self._lock = threading.Lock()

    # ── Path resolution ───────────────────────────────────────────────────────

    @staticmethod
    def _resolve_model_path(model_path: str | Path) -> Path:
        """Resolve model path relative to project root for USB portability."""
        p = Path(model_path)
        if p.is_absolute():
            return p
        # Walk up from this file: providers/ → ai/ → src/ → project_root/
        project_root = Path(__file__).resolve().parent.parent.parent.parent
        return (project_root / p).resolve()

    # ── LLMProvider interface ─────────────────────────────────────────────────

    def is_available(self) -> bool:
        """Return True only when llama-cpp-python is installed and the model file exists."""
        if not _LLAMA_CPP_AVAILABLE:
            logger.warning("llama-cpp-python is not installed.")
            return False
        if not self._model_path.exists():
            logger.warning(f"Model not found: {self._model_path}")
            return False
        return True

    def _build_messages_array(self, prompt: str, system_prompt: str, opts: GenerationOptions) -> list:
        # If 'messages' is provided in extra (e.g. multi-turn history), use it.
        # Otherwise, build a 1-turn conversation.
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
            
        history = opts.extra.get("messages", [])
        if history:
            # Assumes history includes the latest prompt already, but verify:
            if history[-1]["content"] != prompt:
                history = history + [{"role": "user", "content": prompt}]
            for msg in history:
                messages.append(msg)
        else:
            messages.append({"role": "user", "content": prompt})
        return messages

    def _build_raw_prompt(self, messages: list) -> str:
        """Formats the messages array into Qwen3 raw template, appending <think> suppression."""
        raw = ""
        for msg in messages:
            role = msg["role"]
            content = msg["content"]
            raw += f"<|im_start|>{role}\n{content}<|im_end|>\n"
        raw += "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        return raw

    def generate(
        self,
        prompt: str,
        system_prompt: str = "",
        options: Optional[GenerationOptions] = None,
    ) -> GenerationResult:
        """Generate text from a loaded GGUF model with timeout safety."""
        if not self.is_available():
            return GenerationResult(
                text="", success=False,
                error=self._load_error or "Provider unavailable",
                provider="llama_cpp"
            )

        opts = options or self._default_options

        try:
            llm = self._get_or_load(opts)
        except Exception as exc:
            msg = f"Model load failed: {exc}"
            logger.error(msg)
            return GenerationResult(text="", success=False, error=msg, provider="llama_cpp")

        # Handle bypass_thinking for standard non-streaming or extraction
        bypass_thinking = opts.extra.get("bypass_thinking", False)
        messages = self._build_messages_array(prompt, system_prompt, opts)
        
        start = time.time()
        repeat_penalty = float(opts.extra.get("repeat_penalty", 1.15))
        t_lock_req = time.perf_counter()
        try:
            with self._lock:
                lock_wait_ms = (time.perf_counter() - t_lock_req) * 1000.0
                if lock_wait_ms > 200.0:
                    logger.info(f"LlamaCpp lock acquired after {lock_wait_ms:.1f}ms contention wait.")
                if bypass_thinking:
                    raw_prompt = self._build_raw_prompt(messages)
                    response = llm.create_completion(
                        prompt=raw_prompt,
                        temperature=opts.temperature,
                        max_tokens=opts.max_tokens,
                        repeat_penalty=repeat_penalty,
                        stop=["<|im_end|>"]
                    )
                    text = response["choices"][0]["text"]
                else:
                    response = llm.create_chat_completion(
                        messages=messages,
                        temperature=opts.temperature,
                        max_tokens=opts.max_tokens,
                        repeat_penalty=repeat_penalty,
                    )
                    text = response["choices"][0]["message"]["content"]
                
            elapsed = time.time() - start

            if elapsed > opts.timeout_seconds:
                logger.warning(f"Generation exceeded timeout ({elapsed:.1f}s).")

            tokens = response.get("usage", {}).get("completion_tokens", 0)
            return GenerationResult(
                text=text, success=True,
                tokens_generated=tokens, provider="llama_cpp"
            )
        except Exception as exc:
            msg = f"Generation error: {exc}"
            logger.error(msg)
            return GenerationResult(text="", success=False, error=msg, provider="llama_cpp")

    def generate_stream(
        self,
        prompt: str,
        system_prompt: str = "",
        options: Optional[GenerationOptions] = None,
    ):
        """Generate text stream, hiding <think> blocks unless configured otherwise."""
        if not self.is_available():
            yield self._load_error or "Provider unavailable"
            return
            
        opts = options or self._default_options
        try:
            llm = self._get_or_load(opts)
        except Exception as exc:
            logger.error(f"Model load failed: {exc}")
            yield f"Error: {exc}"
            return

        bypass_thinking = opts.extra.get("bypass_thinking", True) # Defaults to True for UI conversation
        repeat_penalty = float(opts.extra.get("repeat_penalty", 1.15))
        messages = self._build_messages_array(prompt, system_prompt, opts)

        t_lock_req = time.perf_counter()
        try:
            with self._lock:
                lock_wait_ms = (time.perf_counter() - t_lock_req) * 1000.0
                if lock_wait_ms > 200.0:
                    logger.info(f"LlamaCpp stream lock acquired after {lock_wait_ms:.1f}ms contention wait.")
                if bypass_thinking:
                    raw_prompt = self._build_raw_prompt(messages)
                    stream = llm.create_completion(
                        prompt=raw_prompt,
                        temperature=opts.temperature,
                        max_tokens=opts.max_tokens,
                        repeat_penalty=repeat_penalty,
                        stream=True,
                        stop=["<|im_end|>"]
                    )
                    for chunk in stream:
                        yield chunk["choices"][0].get("text", "")
                else:
                    stream = llm.create_chat_completion(
                        messages=messages,
                        temperature=opts.temperature,
                        max_tokens=opts.max_tokens,
                        repeat_penalty=repeat_penalty,
                        stream=True
                    )
                    
                    in_think = False
                    for chunk in stream:
                        delta = chunk["choices"][0].get("delta", {})
                        content = delta.get("content", "")
                        if not content:
                            continue
                            
                        if "<think>" in content:
                            in_think = True
                            content = content.replace("<think>", "")
                        
                        if in_think and "</think>" in content:
                            in_think = False
                            content = content.split("</think>")[-1]
                            if not content.strip():
                                continue
                                
                        if not in_think:
                            yield content
                            
        except Exception as exc:
            logger.error(f"Stream error: {exc}")
            yield f"Error: {exc}"

    def shutdown(self) -> None:
        """Release the loaded model to free RAM/VRAM."""
        if self._llm is not None:
            logger.info("Shutting down LlamaCppProvider and unloading model.")
            # llama_cpp_python doesn't have an explicit close, but deleting it frees memory
            self._llm = None

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _get_or_load(self, opts: GenerationOptions) -> "_Llama":
        """Lazily load the model; re-use across calls to preserve KV-cache prefix state."""
        if self._llm is None:
            logger.info(f"Loading model: {self._model_path}")
            extra = getattr(opts, "extra", None) or {}
            n_batch = int(extra.get("n_batch", 512))
            n_threads_batch = int(extra.get("n_threads_batch", opts.threads))
            try:
                self._llm = _Llama(
                    model_path=str(self._model_path),
                    n_ctx=opts.context_size,
                    n_threads=opts.threads,
                    n_threads_batch=n_threads_batch,
                    n_batch=n_batch,
                    n_gpu_layers=opts.gpu_layers,
                    verbose=False,
                )
            except TypeError:
                self._llm = _Llama(
                    model_path=str(self._model_path),
                    n_ctx=opts.context_size,
                    n_threads=opts.threads,
                    n_gpu_layers=opts.gpu_layers,
                    verbose=False,
                )
            logger.info("Model loaded successfully.")
        return self._llm

    # ── Model discovery helper ────────────────────────────────────────────────

    @staticmethod
    def discover_models(search_dir: Optional[str | Path] = None) -> list[Path]:
        """
        Scan a directory for available .gguf files.
        Does NOT load any model.

        Args:
            search_dir: Directory to scan. Defaults to <project_root>/models/.

        Returns:
            Sorted list of discovered .gguf Paths.
        """
        if search_dir is None:
            project_root = Path(__file__).resolve().parent.parent.parent.parent
            search_dir = project_root / "models"

        search_dir = Path(search_dir)
        if not search_dir.exists():
            logger.warning(f"Model discovery: directory not found: {search_dir}")
            return []

        found = sorted(search_dir.glob("*.gguf"))
        logger.info(f"Model discovery: found {len(found)} model(s) in {search_dir}")
        return found

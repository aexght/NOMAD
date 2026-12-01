"""
LLM Interface Module

Responsibility: Provider-agnostic abstraction for local text generation.
No specific model, inference library, or hardware is assumed.
"""

import logging
import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional, Dict, Any


@dataclass
class GenerationOptions:
    """Unified generation parameters, independent of any provider."""
    temperature: float = 0.2          # Low temp → deterministic, better for structured output
    max_tokens: int = 1024
    context_size: int = 4096
    timeout_seconds: float = 60.0
    threads: int = 4
    gpu_layers: int = 0               # 0 = CPU-only; set > 0 to offload to GPU
    extra: Dict[str, Any] = field(default_factory=dict)


@dataclass
class GenerationResult:
    """Structured response from any provider."""
    text: str
    success: bool
    error: Optional[str] = None
    tokens_generated: int = 0
    provider: str = "unknown"


class LLMProvider(ABC):
    """Abstract base that every concrete provider must implement."""

    @abstractmethod
    def is_available(self) -> bool:
        """Return True if the provider is ready to generate (model loaded, etc.)."""

    @abstractmethod
    def generate(
        self,
        prompt: str,
        system_prompt: str = "",
        options: Optional[GenerationOptions] = None,
    ) -> GenerationResult:
        """Generate full text at once."""
        
    @abstractmethod
    def generate_stream(
        self,
        prompt: str,
        system_prompt: str = "",
        options: Optional[GenerationOptions] = None,
    ):
        """Yield chunks of GenerationResult or strings."""
        
    @abstractmethod
    def shutdown(self) -> None:
        """Cleanly release resources (e.g. unload model)."""


class PriorityLock:
    """
    A custom lock that prioritizes high-priority requests (conversations).
    If a high-priority request is waiting, low-priority requests (extractions)
    must wait, even if they arrived first.
    """
    def __init__(self):
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._active_thread = None
        self._waiting_high = 0

    def acquire(self, priority: str = "LOW"):
        is_high = (priority == "HIGH")
        with self._lock:
            if is_high:
                self._waiting_high += 1
                while self._active_thread is not None:
                    self._cond.wait()
                self._waiting_high -= 1
            else:
                # Low priority must wait if ANY thread is active OR if any high priority thread is waiting
                while self._active_thread is not None or self._waiting_high > 0:
                    self._cond.wait()
            self._active_thread = threading.get_ident()

    def release(self):
        with self._lock:
            if self._active_thread == threading.get_ident():
                self._active_thread = None
                self._cond.notify_all()


class PriorityContext:
    """Context manager for acquiring PriorityLock with a specific priority."""
    def __init__(self, plock: PriorityLock, priority: str):
        self.plock = plock
        self.priority = priority
        
    def __enter__(self):
        self.plock.acquire(self.priority)
        return self
        
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.plock.release()


class LLMInterface:
    """
    Thin faade that routes generation requests to a pluggable LLMProvider.
    Consumers depend on this class, never on a concrete provider.
    """

    def __init__(self, provider: LLMProvider):
        self._provider = provider
        self._logger = logging.getLogger("nomad.LLMInterface")
        self._plock = PriorityLock()

    @property
    def provider(self) -> LLMProvider:
        return self._provider

    def is_available(self) -> bool:
        return self._provider.is_available()

    def _get_context(self, priority: str) -> PriorityContext:
        return PriorityContext(self._plock, priority)

    def generate(
        self,
        prompt: str,
        system_prompt: str = "",
        options: Optional[GenerationOptions] = None,
        priority: str = "HIGH"
    ) -> GenerationResult:
        """Route a generation request through the active provider with top-level safety."""
        with self._get_context(priority):
            if not self._provider.is_available():
                self._logger.error("LLM provider is not available.")
                return GenerationResult(text="", success=False, error="Provider unavailable")
            try:
                result = self._provider.generate(prompt, system_prompt, options)
                self._logger.debug(
                    f"Generation completed via {result.provider}: "
                    f"{result.tokens_generated} tokens"
                )
                return result
            except Exception as exc:
                self._logger.error(f"Unexpected generation error: {exc}")
                return GenerationResult(text="", success=False, error=str(exc))
            
    def generate_stream(
        self,
        prompt: str,
        system_prompt: str = "",
        options: Optional[GenerationOptions] = None,
        priority: str = "HIGH"
    ):
        """Route a streaming generation request."""
        with self._get_context(priority):
            if not self._provider.is_available():
                self._logger.error("LLM provider is not available for streaming.")
                yield "Provider unavailable"
                return
                
            try:
                yield from self._provider.generate_stream(prompt, system_prompt, options)
            except Exception as exc:
                self._logger.error(f"Unexpected stream error: {exc}")
                yield f"Error: {exc}"
            
    def shutdown(self) -> None:
        """Release underlying provider resources."""
        with self._get_context("HIGH"):
            self._provider.shutdown()

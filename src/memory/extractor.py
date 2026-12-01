"""
Memory Extractor Module

Responsibility: Converts conversation turns into validated ExtractionResults using an LLM.
Runs asynchronously in a background thread so the main conversation is never blocked.

Queue Strategy (V1):
- Bounded queue (maxsize=10) prevents unbounded memory use on a slow USB machine.
- If the queue is full, the oldest item is dropped (newest conversation wins).
- A daemon worker thread processes items one at a time.
- Extraction failure is logged but never propagates to the conversation thread.
"""

import logging
import queue
import threading
import time
from dataclasses import dataclass
from typing import Optional, List

from src.ai.llm import LLMInterface, GenerationOptions
from src.core.events import EventBus, Event
from src.memory.extraction_schema import ExtractionParser, ExtractionResult
from src.memory.memory_manager import MemoryManager, MemoryCandidate
from src.memory.prompts import EXTRACTION_SYSTEM_PROMPT, build_extraction_prompt

logger = logging.getLogger("nomad.Extractor")

_QUEUE_MAX = 10          # Maximum pending extractions
_SENTINEL = object()     # Poison pill to stop the worker thread


@dataclass
class ExtractionJob:
    """A single unit of work placed onto the extraction queue."""
    conversation_turns: List[dict]
    session_id: str
    options: Optional[GenerationOptions] = None


class MemoryExtractor:
    """
    Asynchronous extraction service.

    Architecture:
        Conversation → ExtractionQueue → Worker Thread
                                                ↓
                                         LLMInterface
                                                ↓
                                        ExtractionParser
                                                ↓
                                        MemoryManager (via candidates)
    """

    def __init__(
        self,
        llm: LLMInterface,
        memory_manager: MemoryManager,
        event_bus: EventBus,
        default_options: Optional[GenerationOptions] = None,
    ):
        self._llm = llm
        self._memory_manager = memory_manager
        self._event_bus = event_bus
        self._default_options = default_options or GenerationOptions(
            temperature=0.2,
            max_tokens=1024,
        )
        self._queue: queue.Queue = queue.Queue(maxsize=_QUEUE_MAX)
        self._worker: Optional[threading.Thread] = None
        self._running = False
        
        # Track conversation activity
        self._is_active = False
        self._event_bus.subscribe("PRESENCE_CHANGED", self._on_presence_changed)

    def _on_presence_changed(self, event: Event):
        new_state = event.payload.get("new_state", "IDLE")
        if new_state in ("IDLE", "OFFLINE", "ERROR"):
            self._is_active = False
        else:
            self._is_active = True

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    def start(self) -> None:
        """Start the background extraction worker."""
        if self._running:
            return
        self._running = True
        self._worker = threading.Thread(
            target=self._run_worker,
            name="nomad-extractor",
            daemon=True,   # Dies with the main process — no blocking on shutdown
        )
        self._worker.start()
        logger.info("Memory extraction worker started.")

    def stop(self) -> None:
        """Gracefully stop the worker (used in tests and clean shutdown)."""
        if not self._running:
            return
        self._running = False
        self._queue.put(_SENTINEL)
        if self._worker:
            self._worker.join(timeout=5.0)
        logger.info("Memory extraction worker stopped.")

    # ── Public API ────────────────────────────────────────────────────────────

    def submit(self, conversation_turns: List[dict], session_id: str,
               options: Optional[GenerationOptions] = None) -> bool:
        """
        Submit a conversation for async extraction.
        Coalesces multiple pending jobs for the same session since the 
        newest job contains the entire conversation history.
        If the queue is full, drops the oldest item.
        """
        if not self._running:
            logger.warning("Extractor not running; job dropped for session: %s", session_id)
            return False

        job = ExtractionJob(conversation_turns, session_id, options)

        with self._queue.mutex:
            # Coalesce: remove older pending jobs for the same session
            new_q = []
            removed_count = 0
            for item in list(self._queue.queue):
                if item is not _SENTINEL and item.session_id == job.session_id:
                    logger.info("Coalescing older extraction job for session: %s", job.session_id)
                    removed_count += 1
                    continue
                new_q.append(item)
            
            self._queue.queue.clear()
            for item in new_q:
                self._queue.queue.append(item)
            
            if removed_count > 0:
                self._queue.unfinished_tasks -= removed_count

            if len(self._queue.queue) >= self._queue.maxsize:
                dropped = self._queue.queue.popleft()
                if dropped is not _SENTINEL:
                    logger.warning("Extraction queue full; dropped oldest job.")
                    self._queue.unfinished_tasks -= 1
            
            self._queue.queue.append(job)
            self._queue.unfinished_tasks += 1
            self._queue.not_empty.notify()

        return True

    def extract_sync(
        self,
        conversation_turns: List[dict],
        session_id: str,
        options: Optional[GenerationOptions] = None,
    ) -> Optional[ExtractionResult]:
        """
        Synchronous extraction — intended for tests and immediate use.
        Does NOT use the queue.
        """
        return self._process_job(
            ExtractionJob(conversation_turns, session_id, options)
        )

    # ── Worker ────────────────────────────────────────────────────────────────

    def _run_worker(self) -> None:
        """Main loop executed by the background thread."""
        while self._running:
            try:
                job = self._queue.get(timeout=1.0)
            except queue.Empty:
                continue

            if job is _SENTINEL:
                break
                
            # Yield if active conversation is running
            while self._is_active and self._running:
                time.sleep(0.5)
                
            if not self._running:
                break

            try:
                self._process_job(job)
            except Exception as e:
                # Catch unexpected failures so the daemon thread doesn't die silently.
                # BaseExceptions (SystemExit, KeyboardInterrupt) will still terminate cleanly.
                logger.error("Unexpected error in memory extraction worker loop: %s", e, exc_info=True)
            finally:
                self._queue.task_done()

    def _process_job(self, job: ExtractionJob) -> Optional[ExtractionResult]:
        """
        Core extraction pipeline for a single job.
        All failure modes are caught here — nothing leaks to the conversation thread.
        """
        logger.info("Memory extraction started for session: %s", job.session_id)
        self._event_bus.publish(Event(
            "MEMORY_EXTRACTION_STARTED", "MemoryExtractor",
            {"session_id": job.session_id}           # No raw content in events
        ))

        opts = job.options or self._default_options

        # ── Step 1: Build prompt ─────────────────────────────────────────────
        user_prompt = build_extraction_prompt(job.conversation_turns)

        # ── Step 2: Generate ─────────────────────────────────────────────────
        try:
            if opts.extra is None:
                opts.extra = {}
            else:
                opts.extra = dict(opts.extra)
            opts.extra["bypass_thinking"] = True

            result = self._llm.generate(
                prompt=user_prompt,
                system_prompt=EXTRACTION_SYSTEM_PROMPT,
                options=opts,
                priority="LOW"
            )
        except Exception as exc:
            self._fail(job.session_id, f"LLM generate() raised: {exc}")
            return None

        if not result.success:
            self._fail(job.session_id, result.error or "Unknown LLM error")
            return None

        # ── Step 3: Parse (trust boundary) ───────────────────────────────────
        extraction = ExtractionParser.parse_json(result.text)
        if extraction is None:
            self._fail(job.session_id, "ExtractionParser rejected LLM output")
            return None

        # ── Step 4: Forward candidates to MemoryManager ──────────────────────
        candidate_count = 0
        if extraction.worth_remembering:
            candidates: List[MemoryCandidate] = extraction.to_candidates(
                source_id=job.session_id
            )
            for candidate in candidates:
                self._memory_manager.process_candidate(candidate)
                candidate_count += 1

        logger.info(
            "Memory extraction completed for session %s: %d candidate(s).",
            job.session_id, candidate_count
        )
        self._event_bus.publish(Event(
            "MEMORY_EXTRACTION_COMPLETED", "MemoryExtractor",
            {"session_id": job.session_id, "candidates": candidate_count}
        ))

        return extraction

    def _fail(self, session_id: str, reason: str) -> None:
        """Unified failure path — logs and fires event, never raises."""
        logger.error("Memory extraction failed for session %s: %s", session_id, reason)
        self._event_bus.publish(Event(
            "MEMORY_EXTRACTION_FAILED", "MemoryExtractor",
            {"session_id": session_id}               # Reason omitted from event payload intentionally
        ))

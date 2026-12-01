"""
Memory Manager Module

Responsibility: Applies memory-domain rules to create, validate, score, retrieve, update, and manage memories.
Strictly decoupled from LLM text generation and raw extraction. Interacts exclusively with StorageBackend.
"""

import time
import math
import logging
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, field

from src.core.events import EventBus, Event
from src.memory.storage import StorageBackend

# Configuration Constants
MEMORY_TYPES = {"IDENTITY", "EPISODIC", "PROJECT", "KNOWLEDGE"}
VALID_STATUSES = {"ACTIVE", "SUPERSEDED", "ARCHIVED", "DELETED"}

DEFAULT_IMPORTANCE = {
    "IDENTITY": 90,
    "PROJECT": 80,
    "KNOWLEDGE": 60,
    "EPISODIC": 50
}

DEFAULT_CONFIDENCE = 0.8

# Configurable Weights for V1 Retrieval Math
WEIGHTS = {
    "lexical": 0.30,
    "importance": 0.30,
    "confidence": 0.20,
    "project_bonus": 0.05,
    "identity_bonus": 0.05
}

@dataclass
class MemoryCandidate:
    """Domain representation of a proposed memory before validation and persistence."""
    memory_type: str
    content: str
    fact_key: Optional[str] = None
    project_id: Optional[str] = None
    topics: List[str] = field(default_factory=list)
    tags: List[str] = field(default_factory=list)
    importance: Optional[int] = None
    confidence: Optional[float] = None
    source_id: Optional[str] = None

@dataclass
class RetrievalResult:
    """Structured result containing a validated memory and its retrieval reasoning."""
    memory: Dict[str, Any]
    score: float
    reasoning: Dict[str, float]

class MemoryManager:
    """
    Central brain for memory rules, deduplication, scoring, and lifecycle management.
    """
    
    def __init__(self, storage: StorageBackend, event_bus: EventBus):
        self.storage = storage
        self.event_bus = event_bus
        self.logger = logging.getLogger("nomad.MemoryManager")

    def _get_table(self, memory_type: str) -> str:
        """Map domain types to storage tables."""
        mapping = {
            "IDENTITY": "identity_memories",
            "EPISODIC": "episodic_memories",
            "PROJECT": "project_memories",
            "KNOWLEDGE": "knowledge_memories"
        }
        if memory_type not in mapping:
            raise ValueError(f"Unknown memory type: {memory_type}")
        return mapping[memory_type]

    def _get_content_field(self, memory_dict: Dict[str, Any], memory_type: str) -> str:
        """Map memory dict fields back to generalized text content."""
        if memory_type == "IDENTITY": return memory_dict.get("fact_value", "")
        if memory_type == "EPISODIC": return memory_dict.get("summary", "")
        if memory_type == "KNOWLEDGE": return memory_dict.get("fact", "")
        if memory_type == "PROJECT": return memory_dict.get("name", "")
        return ""

    def _validate_candidate(self, candidate: MemoryCandidate) -> bool:
        """Deterministic validation bounds."""
        if not candidate.content or not candidate.content.strip():
            self.logger.warning("Rejected memory: Content is empty.")
            return False
            
        if candidate.memory_type not in MEMORY_TYPES:
            self.logger.warning(f"Rejected memory: Invalid type {candidate.memory_type}")
            return False
            
        if candidate.importance is not None and not (1 <= candidate.importance <= 100):
            self.logger.warning("Rejected memory: Importance out of bounds (1-100).")
            return False
            
        if candidate.confidence is not None and not (0.0 <= candidate.confidence <= 1.0):
            self.logger.warning("Rejected memory: Confidence out of bounds (0.0-1.0).")
            return False
            
        return True

    def _apply_defaults(self, candidate: MemoryCandidate) -> None:
        """Apply safe deterministic scoring defaults if omitted by extractor."""
        if candidate.importance is None:
            candidate.importance = DEFAULT_IMPORTANCE.get(candidate.memory_type, 50)
        if candidate.confidence is None:
            candidate.confidence = DEFAULT_CONFIDENCE

    def _candidate_to_dict(self, candidate: MemoryCandidate) -> Dict[str, Any]:
        """Convert a validated candidate into a storage-ready payload."""
        import json
        
        if candidate.memory_type == "PROJECT":
            return {
                "name": candidate.content.strip(),
                "status": "active",
                "current_milestone": "Initiated",
                "created_at": time.time(),
                "updated_at": time.time()
            }
            
        base = {
            "confidence": candidate.confidence,
            "importance": candidate.importance,
            "status": "ACTIVE",
            "created_at": time.time(),
            "updated_at": time.time(),
            "source_id": candidate.source_id
        }
        
        if candidate.memory_type == "IDENTITY":
            base.update({
                "fact_key": candidate.fact_key or "unknown",
                "fact_value": candidate.content.strip(),
                "tags": json.dumps(candidate.tags)
            })
        elif candidate.memory_type == "EPISODIC":
            base.update({
                "summary": candidate.content.strip(),
                "topics": json.dumps(candidate.topics),
                "project_id": candidate.project_id,
                "timestamp": time.time()
            })
        elif candidate.memory_type == "KNOWLEDGE":
            base.update({
                "topic": candidate.topics[0] if candidate.topics else "general",
                "fact": candidate.content.strip(),
                "tags": json.dumps(candidate.tags)
            })
            
        return base

    def process_candidate(self, candidate: MemoryCandidate) -> Optional[str]:
        """
        Process a new memory candidate through the lifecycle pipeline:
        Validation -> Defaults -> Duplicate Check -> Supersession -> Storage.
        """
        if not self._validate_candidate(candidate):
            return None
            
        self._apply_defaults(candidate)
        table = self._get_table(candidate.memory_type)

        # 1. Deterministic Duplicate Detection (V1)
        duplicate = self._check_duplicate(candidate, table)
        if duplicate:
            return self._reinforce_memory(duplicate, table)

        # 2. Deterministic Supersession (V1 - primarily Identity key replacement)
        superseded_id = self._check_supersession(candidate, table)

        # 3. Storage persistence
        data = self._candidate_to_dict(candidate)
        try:
            new_id = self.storage.insert(table, data)
            
            if superseded_id:
                self.storage.mark_superseded(table, old_id=superseded_id, new_id=new_id)
                self.logger.info(f"Memory supersession executed: {superseded_id} -> {new_id}")
                self.event_bus.publish(Event("MEMORY_SUPERSEDED", "MemoryManager", {"old_id": superseded_id, "new_id": new_id, "type": candidate.memory_type}))
            else:
                self.logger.info(f"Memory stored: id={new_id} type={candidate.memory_type}")
                self.event_bus.publish(Event("MEMORY_STORED", "MemoryManager", {"id": new_id, "type": candidate.memory_type}))
                
            return new_id
        except Exception as e:
            self.logger.error(f"Failed to process candidate: {e}")
            return None

    def _check_duplicate(self, candidate: MemoryCandidate, table: str) -> Optional[Dict[str, Any]]:
        """Identify exact normalized content matches via FTS5 to prevent bloat."""
        # Clean quotes to avoid SQLite FTS5 syntax errors
        safe_query = candidate.content.replace('"', '').strip()
        if not safe_query: return None
        
        fts_query = f'"{safe_query}"'
        results = self.storage.search_fts(fts_query, limit=10)
        
        for res in results:
            if res["memory_type"] == table:
                mem = self.storage.get_by_id(table, res["memory_id"])
                if mem and mem.get("status") == "ACTIVE":
                    mem_content = self._get_content_field(mem, candidate.memory_type)
                    if mem_content.strip().lower() == candidate.content.strip().lower():
                        return mem
        return None

    def _reinforce_memory(self, memory: Dict[str, Any], table: str) -> str:
        """Apply safe constraints to boost confidence and importance upon repetition."""
        mem_id = memory["id"]
        # Boost confidence by 0.05 maxing at 1.0
        new_conf = min(1.0, float(memory.get("confidence", 0.5)) + 0.05)
        # Boost importance by 2 maxing at 100
        new_imp = min(100, int(memory.get("importance", 50)) + 2)
        
        update_data = {
            "confidence": new_conf,
            "importance": new_imp,
            "updated_at": time.time()
        }
        try:
            self.storage.update(table, mem_id, update_data)
            self.logger.info(f"Memory reinforced: id={mem_id}")
            self.event_bus.publish(Event("MEMORY_UPDATED", "MemoryManager", {"id": mem_id, "type": table, "action": "reinforced"}))
        except Exception as e:
            self.logger.error(f"Reinforcement storage error: {e}")
        return mem_id

    def _check_supersession(self, candidate: MemoryCandidate, table: str) -> Optional[str]:
        """V1 Deterministic supersession - checks if a new Identity fact_key replaces an old one."""
        if candidate.memory_type == "IDENTITY" and candidate.fact_key:
            safe_query = candidate.fact_key.replace('"', '').strip()
            if not safe_query: return None
            
            fts_query = f'"{safe_query}"'
            results = self.storage.search_fts(fts_query, limit=20)
            
            for res in results:
                if res["memory_type"] == table:
                    mem = self.storage.get_by_id(table, res["memory_id"])
                    if mem and mem.get("status") == "ACTIVE" and mem.get("fact_key") == candidate.fact_key:
                        return mem["id"]
        return None

    def retrieve(self, query: str, active_project_id: Optional[str] = None, limit: int = 5) -> List[RetrievalResult]:
        """
        V1 Retrieval system. Uses Storage FTS5 for candidates, then applies the domain-level
        weighted relevance scoring model to generate ranking results.
        """
        safe_query = query.replace('"', '').strip()
        if not safe_query: return []
        
        fts_query = f'"{safe_query}"'
        # Request a larger pool from DB to mathematically filter the best
        fts_results = self.storage.search_fts(fts_query, limit=limit * 3)
        
        scored_results = []
        for res in fts_results:
            table = res["memory_type"]
            mem_id = res["memory_id"]
            rank = res["rank"]
            
            memory = self.storage.get_by_id(table, mem_id)
            if not memory or memory.get("status") != "ACTIVE":
                continue
                
            scored = self._calculate_score(memory, table, rank, active_project_id)
            scored_results.append(scored)
            
        # Sort sequentially by absolute score descending
        scored_results.sort(key=lambda x: x.score, reverse=True)
        return scored_results[:limit]

    def _calculate_score(self, memory: Dict[str, Any], table: str, fts_rank: float, active_project_id: Optional[str]) -> RetrievalResult:
        """
        Apply the memory scoring algorithm using dynamic decay and constant weights.
        """
        # Normalize FTS5 negative rank: 0 is worst, 1 is best perfect match
        lexical_norm = 1.0 / (1.0 + abs(fts_rank))
        
        importance_normalized = int(memory.get("importance", 50)) / 100.0
        confidence_norm = float(memory.get("confidence", 0.5))
        
        # Recency Exponential Decay Strategy
        created_at = float(memory.get("created_at", time.time()))
        age_seconds = max(0.0, time.time() - created_at)
        
        if importance_normalized >= 0.95:
            # Absolute identity/directives never decay
            decay_factor = 1.0
        else:
            # Calculate half-life scaling from 1 day to 365 days based strictly on importance
            half_life_days = 1.0 + (importance_normalized * 364.0)
            half_life_seconds = half_life_days * 86400.0
            lam = 0.693 / half_life_seconds
            decay_factor = math.exp(-lam * age_seconds)
            
        project_bonus = 1.0 if (table == "episodic_memories" and memory.get("project_id") == active_project_id and active_project_id) else 0.0
        identity_bonus = 1.0 if table == "identity_memories" else 0.0
        
        w = WEIGHTS
        raw_score = (
            (lexical_norm * w["lexical"]) +
            (importance_normalized * decay_factor * w["importance"]) +
            (confidence_norm * w["confidence"]) +
            (project_bonus * w["project_bonus"]) +
            (identity_bonus * w["identity_bonus"])
        )
        
        return RetrievalResult(
            memory=memory,
            score=raw_score,
            reasoning={
                "lexical": lexical_norm,
                "importance_normalized": importance_normalized,
                "decay": decay_factor,
                "confidence": confidence_norm,
                "project_bonus": project_bonus,
                "identity_bonus": identity_bonus
            }
        )

    # --- User Controls & Explicit Interface Commands ---
    
    def get_memory(self, memory_type: str, memory_id: str) -> Optional[Dict[str, Any]]:
        return self.storage.get_by_id(self._get_table(memory_type), memory_id)

    def update_memory(self, memory_type: str, memory_id: str, updates: Dict[str, Any]) -> bool:
        """Updates arbitrary metadata gracefully."""
        try:
            updates["updated_at"] = time.time()
            self.storage.update(self._get_table(memory_type), memory_id, updates)
            self.event_bus.publish(Event("MEMORY_UPDATED", "MemoryManager", {"id": memory_id, "type": memory_type}))
            return True
        except Exception as e:
            self.logger.error(f"Failed to update memory: {e}")
            return False

    def archive_memory(self, memory_type: str, memory_id: str) -> bool:
        """Lifecycle transition to ARCHIVED."""
        return self.update_memory(memory_type, memory_id, {"status": "ARCHIVED"})

    def delete_memory(self, memory_type: str, memory_id: str) -> bool:
        """Lifecycle transition to DELETED (Soft Delete)."""
        success = self.update_memory(memory_type, memory_id, {"status": "DELETED"})
        if success:
            self.logger.info(f"User deleted memory: {memory_id}")
            self.event_bus.publish(Event("MEMORY_DELETED", "MemoryManager", {"id": memory_id, "type": memory_type}))
        return success

    def restore_memory(self, memory_type: str, memory_id: str) -> bool:
        """Lifecycle transition from ARCHIVED/DELETED back to ACTIVE."""
        mem = self.get_memory(memory_type, memory_id)
        if mem and mem.get("status") in {"ARCHIVED", "DELETED"}:
            return self.update_memory(memory_type, memory_id, {"status": "ACTIVE"})
        return False

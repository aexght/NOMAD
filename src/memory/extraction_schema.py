"""
Extraction Schema Module

Defines the strict JSON contract expected from the future LLM extraction engine.
Enforces the "Zero-Memory" rule to prevent dementia-by-spam.
The LLM is treated as an untrusted narrator; its output is sanitized here before reaching the MemoryManager.
"""

import json
import logging
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, field
from src.memory.memory_manager import MemoryCandidate, MEMORY_TYPES

logger = logging.getLogger("nomad.ExtractionSchema")

@dataclass
class ExtractedMemory:
    """Raw, untrusted memory extracted by the LLM."""
    memory_type: str
    content: str
    importance: int
    confidence: float
    reasoning: str
    fact_key: Optional[str] = None
    project_id: Optional[str] = None
    topics: List[str] = field(default_factory=list)
    tags: List[str] = field(default_factory=list)

@dataclass
class ExtractionResult:
    """The sanitized result of an LLM extraction pass."""
    worth_remembering: bool
    reasoning: str
    memories: List[ExtractedMemory] = field(default_factory=list)

    def to_candidates(self, source_id: str) -> List[MemoryCandidate]:
        """Converts the parsed extraction into validated domain candidates for the MemoryManager."""
        if not self.worth_remembering:
            return []
            
        candidates = []
        for m in self.memories:
            c = MemoryCandidate(
                memory_type=m.memory_type,
                content=m.content,
                fact_key=m.fact_key,
                project_id=m.project_id,
                topics=m.topics,
                tags=m.tags,
                importance=m.importance,
                confidence=m.confidence,
                source_id=source_id
            )
            candidates.append(c)
        return candidates

class ExtractionParser:
    """Parses untrusted JSON payloads into strictly validated ExtractionResults."""
    
    @staticmethod
    def parse_json(json_str: str) -> Optional[ExtractionResult]:
        """Safely decode and sanitize LLM JSON output."""
        try:
            # Clean markdown code blocks if the LLM hallucinates formatting
            clean_str = json_str.strip()
            if clean_str.startswith("```json"):
                clean_str = clean_str[7:]
            if clean_str.endswith("```"):
                clean_str = clean_str[:-3]
                
            data = json.loads(clean_str.strip())
            
            # The explicit gatekeeper
            worth_remembering = bool(data.get("worth_remembering", False))
            reasoning = str(data.get("reasoning", ""))
            
            # If the LLM correctly identified transient spam, discard instantly.
            if not worth_remembering:
                return ExtractionResult(worth_remembering=False, reasoning=reasoning, memories=[])
            
            raw_memories = data.get("memories", [])
            parsed_memories = []
            
            for rm in raw_memories:
                mem_type = str(rm.get("memory_type", "")).upper()
                if mem_type not in MEMORY_TYPES:
                    logger.warning(f"Skipping extraction: invalid memory type {mem_type}")
                    continue
                    
                mem = ExtractedMemory(
                    memory_type=mem_type,
                    content=str(rm.get("content", "")).strip(),
                    importance=int(rm.get("importance", 50)),
                    confidence=float(rm.get("confidence", 0.8)),
                    reasoning=str(rm.get("reasoning", "")),
                    fact_key=rm.get("fact_key"),
                    project_id=rm.get("project_id"),
                    topics=rm.get("topics", []),
                    tags=rm.get("tags", [])
                )
                parsed_memories.append(mem)
                
            return ExtractionResult(
                worth_remembering=True, 
                reasoning=reasoning, 
                memories=parsed_memories
            )
        except (json.JSONDecodeError, ValueError, TypeError) as e:
            logger.error(f"Failed to parse extraction schema: {e}")
            return None
            
    @staticmethod
    def get_system_prompt_instructions() -> str:
        """Returns the rigorous instructions to pass to the LLM (Sprint 4E prep)."""
        return '''You are Nomad's Memory Extraction Engine.
Your job is to determine if a recent conversation contains facts worth storing in long-term memory.

CRITICAL RULE: Most conversations DO NOT contain long-term memory. 
You MUST prioritize returning "worth_remembering": false over storing spam.

DO NOT STORE:
- Greetings ("Hello", "Good morning")
- Small talk ("How are you?", "I'm tired")
- Temporary questions ("What is 2+2?", "What's the weather?")
- Casual jokes or reactions ("lol", "okay", "hmm")
- Transient emotional statements ("I'm annoyed right now")
- Information with no future usefulness

JSON SCHEMA FORMAT:
{
    "worth_remembering": boolean,
    "reasoning": "Explain why this contains long-term facts or why it is transient spam.",
    "memories": [
        {
            "memory_type": "IDENTITY" | "EPISODIC" | "PROJECT" | "KNOWLEDGE",
            "content": "The fact or summary",
            "importance": int (1-100),
            "confidence": float (0.0-1.0),
            "reasoning": "Why this specific memory is important",
            "fact_key": string | null,
            "project_id": string | null,
            "topics": [string],
            "tags": [string]
        }
    ]
}'''

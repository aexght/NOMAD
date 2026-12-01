# NOMAD: Memory Architecture & Storage Backend

This document details the long-term memory systems, background extraction queue, and local SQLite databases in Project Nomad.

---

## 1. Storage Databases

Nomad maintains two independent local SQLite databases located in `memory_data/`:

| Database Path | Purpose | Key Tables |
| :--- | :--- | :--- |
| `memory_data/nomad_memory.sqlite` | Long-term episodic memories & turn history | `conversations`, `turns`, `episodic_memories`, `identity_memories` |
| `memory_data/knowledge.sqlite` | Offline general knowledge & technical concepts | `topics`, `facts`, `categories` |

---

## 2. Episodic Memory Schema ([`src/memory/storage.py`](../src/memory/storage.py))

```sql
-- Conversation sessions
CREATE TABLE conversations (
    id TEXT PRIMARY KEY,
    start_time TIMESTAMP,
    end_time TIMESTAMP,
    summary TEXT
);

-- Individual conversational turns
CREATE TABLE turns (
    id TEXT PRIMARY KEY,
    conversation_id TEXT,
    speaker TEXT, -- 'user' or 'nomad'
    utterance TEXT,
    timestamp TIMESTAMP,
    FOREIGN KEY(conversation_id) REFERENCES conversations(id)
);

-- Extracted long-term memories
CREATE TABLE episodic_memories (
    id TEXT PRIMARY KEY,
    conversation_id TEXT,
    summary TEXT NOT NULL,
    importance INTEGER, -- 1 to 100
    confidence REAL,    -- 0.0 to 1.0
    created_at TIMESTAMP,
    last_accessed TIMESTAMP,
    FOREIGN KEY(conversation_id) REFERENCES conversations(id)
);

-- Core user identity memories
CREATE TABLE identity_memories (
    fact_key TEXT PRIMARY KEY,
    fact_value TEXT NOT NULL,
    confidence REAL,
    updated_at TIMESTAMP
);
```

---

## 3. Background Memory Extractor ([`src/memory/extractor.py`](../src/memory/extractor.py))

To keep real-time voice latency low, long-term memory extraction never runs synchronously during conversation:
1. **Turn Enqueuing**: When a turn completes, it is pushed onto an in-memory extraction queue (`MemoryExtractor._queue`).
2. **Background Processing**: A low-priority background daemon thread processes queued turns when the conversation loop is IDLE.
3. **Structured Schema Parsing**: The background worker sends the turn transcript to Qwen with a specialized JSON extraction schema (`src/memory/extraction_schema.py`).
4. **Validation & Deduplication**: High-confidence facts (importance >= 40, confidence >= 0.7) are inserted into `nomad_memory.sqlite`. Trivial conversational filler is rejected.

"""
Storage Module

Responsibility: Disk-level read/write operations for memory data using SQLite.
Provides persistent storage primitives exclusively. 
No business logic, no LLM extraction, no scoring logic.
"""

import sqlite3
import logging
import threading
import uuid
import os
from pathlib import Path
from typing import Dict, List, Any, Optional

# Schema encompassing all memory layers, raw conversations, and the unified FTS5 index.
# Supports future embedding additions and uses triggers for automatic FTS indexing.
SCHEMA = """
CREATE TABLE IF NOT EXISTS project_memories (
    id TEXT PRIMARY KEY,
    name TEXT,
    status TEXT,
    current_milestone TEXT,
    previous_milestones TEXT,
    next_milestone TEXT,
    created_at REAL,
    updated_at REAL
);

CREATE TABLE IF NOT EXISTS conversations (
    id TEXT PRIMARY KEY,
    session_id TEXT,
    timestamp REAL,
    role TEXT,
    content TEXT,
    retention_policy TEXT,
    status TEXT
);

CREATE TABLE IF NOT EXISTS identity_memories (
    id TEXT PRIMARY KEY,
    fact_key TEXT,
    fact_value TEXT,
    confidence REAL,
    importance INTEGER,
    status TEXT,
    superseded_by TEXT,
    tags TEXT,
    source_id TEXT,
    embedding_blob BLOB,
    created_at REAL,
    updated_at REAL,
    FOREIGN KEY(superseded_by) REFERENCES identity_memories(id)
);

CREATE TABLE IF NOT EXISTS episodic_memories (
    id TEXT PRIMARY KEY,
    timestamp REAL,
    summary TEXT,
    importance INTEGER,
    confidence REAL,
    topics TEXT,
    status TEXT,
    project_id TEXT,
    source_id TEXT,
    embedding_blob BLOB,
    created_at REAL,
    updated_at REAL,
    FOREIGN KEY(project_id) REFERENCES project_memories(id)
);

CREATE TABLE IF NOT EXISTS knowledge_memories (
    id TEXT PRIMARY KEY,
    topic TEXT,
    fact TEXT,
    confidence REAL,
    importance INTEGER,
    status TEXT,
    tags TEXT,
    source_id TEXT,
    embedding_blob BLOB,
    created_at REAL,
    updated_at REAL
);

-- Unified Lexical Search Index (FTS5)
CREATE VIRTUAL TABLE IF NOT EXISTS fts_index USING fts5(
    memory_type UNINDEXED,
    memory_id UNINDEXED,
    content,
    tokenize='porter'
);

-- Triggers for FTS Auto-indexing (Identity)
CREATE TRIGGER IF NOT EXISTS idx_ident_insert AFTER INSERT ON identity_memories BEGIN
    INSERT INTO fts_index(memory_type, memory_id, content) VALUES ('identity_memories', new.id, COALESCE(new.fact_value, '') || ' ' || COALESCE(new.fact_key, '') || ' ' || COALESCE(new.tags, ''));
END;
CREATE TRIGGER IF NOT EXISTS idx_ident_update AFTER UPDATE ON identity_memories BEGIN
    DELETE FROM fts_index WHERE memory_type='identity_memories' AND memory_id=old.id;
    INSERT INTO fts_index(memory_type, memory_id, content) VALUES ('identity_memories', new.id, COALESCE(new.fact_value, '') || ' ' || COALESCE(new.fact_key, '') || ' ' || COALESCE(new.tags, ''));
END;
CREATE TRIGGER IF NOT EXISTS idx_ident_delete AFTER DELETE ON identity_memories BEGIN
    DELETE FROM fts_index WHERE memory_type='identity_memories' AND memory_id=old.id;
END;

-- Triggers for FTS Auto-indexing (Episodic)
CREATE TRIGGER IF NOT EXISTS idx_episodic_insert AFTER INSERT ON episodic_memories BEGIN
    INSERT INTO fts_index(memory_type, memory_id, content) VALUES ('episodic_memories', new.id, COALESCE(new.summary, '') || ' ' || COALESCE(new.topics, ''));
END;
CREATE TRIGGER IF NOT EXISTS idx_episodic_update AFTER UPDATE ON episodic_memories BEGIN
    DELETE FROM fts_index WHERE memory_type='episodic_memories' AND memory_id=old.id;
    INSERT INTO fts_index(memory_type, memory_id, content) VALUES ('episodic_memories', new.id, COALESCE(new.summary, '') || ' ' || COALESCE(new.topics, ''));
END;
CREATE TRIGGER IF NOT EXISTS idx_episodic_delete AFTER DELETE ON episodic_memories BEGIN
    DELETE FROM fts_index WHERE memory_type='episodic_memories' AND memory_id=old.id;
END;

-- Triggers for FTS Auto-indexing (Knowledge)
CREATE TRIGGER IF NOT EXISTS idx_knowledge_insert AFTER INSERT ON knowledge_memories BEGIN
    INSERT INTO fts_index(memory_type, memory_id, content) VALUES ('knowledge_memories', new.id, COALESCE(new.fact, '') || ' ' || COALESCE(new.topic, '') || ' ' || COALESCE(new.tags, ''));
END;
CREATE TRIGGER IF NOT EXISTS idx_knowledge_update AFTER UPDATE ON knowledge_memories BEGIN
    DELETE FROM fts_index WHERE memory_type='knowledge_memories' AND memory_id=old.id;
    INSERT INTO fts_index(memory_type, memory_id, content) VALUES ('knowledge_memories', new.id, COALESCE(new.fact, '') || ' ' || COALESCE(new.topic, '') || ' ' || COALESCE(new.tags, ''));
END;
CREATE TRIGGER IF NOT EXISTS idx_knowledge_delete AFTER DELETE ON knowledge_memories BEGIN
    DELETE FROM fts_index WHERE memory_type='knowledge_memories' AND memory_id=old.id;
END;
"""

class StorageBackend:
    """
    Abstracts local primitive file system operations for persistent memory.
    Implements safeguards for USB longevity and concurrency.
    """
    
    # Whitelist tables strictly to prevent SQL injection vulnerabilities
    VALID_TABLES = {
        "identity_memories",
        "episodic_memories",
        "project_memories",
        "knowledge_memories",
        "conversations",
        "fts_index"
    }

    def __init__(self, db_path: Optional[str | Path] = None):
        self.logger = logging.getLogger("nomad.StorageBackend")
        # Global write lock for concurrency safety across application threads
        self._write_lock = threading.RLock()
        
        if db_path:
            self.db_path = Path(db_path).resolve()
        else:
            root_dir = Path(__file__).resolve().parent.parent.parent
            self.db_path = root_dir / "memory_data" / "nomad.db"
            
        self._conn = None

    def _get_conn(self) -> sqlite3.Connection:
        """Retrieves or creates a thread-safe SQLite connection securely."""
        if self._conn is None:
            try:
                # Ensure the path exists gracefully
                self.db_path.parent.mkdir(parents=True, exist_ok=True)
                
                # Check if we operate in a read-only context to avoid fatal crashes
                mode = "rwc"
                if self.db_path.exists() and not os.access(self.db_path.parent, os.W_OK):
                     mode = "ro"
                     self.logger.warning("Database directory is read-only. Fallback to RO mode.")

                uri_path = self.db_path.as_posix()
                
                # Timeout handles locked concurrent writes cleanly instead of crashing
                conn = sqlite3.connect(f"file:{uri_path}?mode={mode}", uri=True, timeout=10.0, check_same_thread=False)
                conn.row_factory = sqlite3.Row
                
                try:
                    if mode != "ro":
                        # USB Longevity & Safety Settings:
                        # WAL enables parallel reads while a write occurs.
                        # Synchronous=FULL forces flush to disk to prevent corruption on unexpected USB pulls.
                        conn.execute("PRAGMA journal_mode=WAL;")
                        conn.execute("PRAGMA synchronous=FULL;")
                    
                    conn.execute("PRAGMA foreign_keys=ON;")
                except sqlite3.Error:
                    conn.close()
                    raise
                
                self._conn = conn
            except sqlite3.Error as e:
                self.logger.error(f"Storage connection failed: {e}")
                raise
                
        return self._conn

    def initialize_database(self) -> None:
        """Creates the necessary schemas and triggers."""
        with self._write_lock:
            try:
                conn = self._get_conn()
                conn.executescript(SCHEMA)
                conn.commit()
                self.logger.info(f"Database schema validated successfully at {self.db_path}")
            except sqlite3.Error as e:
                self.logger.critical(f"Failed to initialize database schemas: {e}")
                raise

    def integrity_check(self) -> bool:
        """Run SQLite internal integrity verification."""
        try:
            conn = self._get_conn()
            cursor = conn.execute("PRAGMA integrity_check;")
            result = cursor.fetchone()
            if result and result[0].lower() == "ok":
                return True
            self.logger.error(f"Database integrity check failed: {result[0] if result else 'Unknown Error'}")
            return False
        except sqlite3.Error as e:
            self.logger.error(f"Failed to run integrity check: {e}")
            return False

    def insert(self, table: str, data: Dict[str, Any]) -> str:
        """Insert a generic row into a whitelist-validated table."""
        if table not in self.VALID_TABLES:
            raise ValueError(f"Invalid table designation: {table}")
            
        if "id" not in data:
            data["id"] = str(uuid.uuid4())
            
        columns = ', '.join(data.keys())
        placeholders = ', '.join(['?' for _ in data])
        values = tuple(data.values())
        
        sql = f"INSERT INTO {table} ({columns}) VALUES ({placeholders})"
        
        with self._write_lock:
            try:
                conn = self._get_conn()
                conn.execute(sql, values)
                conn.commit()
                return data["id"]
            except sqlite3.Error as e:
                conn.rollback()
                self.logger.error(f"Insert failed on {table}: {e}")
                raise

    def get_by_id(self, table: str, record_id: str) -> Optional[Dict[str, Any]]:
        """Retrieve a specific record by its UUID."""
        if table not in self.VALID_TABLES:
            raise ValueError(f"Invalid table designation: {table}")
            
        sql = f"SELECT * FROM {table} WHERE id = ?"
        try:
            conn = self._get_conn()
            cursor = conn.execute(sql, (record_id,))
            row = cursor.fetchone()
            return dict(row) if row else None
        except sqlite3.Error as e:
            self.logger.error(f"Retrieval failed for {record_id} in {table}: {e}")
            return None

    def update(self, table: str, record_id: str, data: Dict[str, Any]) -> None:
        """Update fields for a specific record."""
        if table not in self.VALID_TABLES:
            raise ValueError(f"Invalid table designation: {table}")
            
        set_clause = ', '.join([f"{k} = ?" for k in data.keys()])
        values = tuple(data.values()) + (record_id,)
        
        sql = f"UPDATE {table} SET {set_clause} WHERE id = ?"
        
        with self._write_lock:
            try:
                conn = self._get_conn()
                conn.execute(sql, values)
                conn.commit()
            except sqlite3.Error as e:
                conn.rollback()
                self.logger.error(f"Update failed for {record_id} in {table}: {e}")
                raise

    def delete(self, table: str, record_id: str) -> None:
        """Hard-delete a record. Caution: Destructive operation."""
        if table not in self.VALID_TABLES:
            raise ValueError(f"Invalid table designation: {table}")
            
        sql = f"DELETE FROM {table} WHERE id = ?"
        
        with self._write_lock:
            try:
                conn = self._get_conn()
                conn.execute(sql, (record_id,))
                conn.commit()
            except sqlite3.Error as e:
                conn.rollback()
                self.logger.error(f"Delete failed for {record_id} in {table}: {e}")
                raise

    def list_records(self, table: str, limit: int = 100, offset: int = 0) -> List[Dict[str, Any]]:
        """List records chronologically with pagination limits."""
        if table not in self.VALID_TABLES:
            raise ValueError(f"Invalid table designation: {table}")
            
        sql = f"SELECT * FROM {table} LIMIT ? OFFSET ?"
        try:
            conn = self._get_conn()
            cursor = conn.execute(sql, (limit, offset))
            return [dict(row) for row in cursor.fetchall()]
        except sqlite3.Error as e:
            self.logger.error(f"Failed to list records for {table}: {e}")
            return []

    def mark_superseded(self, table: str, old_id: str, new_id: Optional[str] = None) -> None:
        """Update status to SUPERSEDED, optionally linking to the new replacing memory."""
        if table not in {"identity_memories", "episodic_memories", "knowledge_memories"}:
            raise ValueError(f"Table {table} does not structurally support superseding status.")
            
        with self._write_lock:
            try:
                conn = self._get_conn()
                # identity_memories specifically enforces the superseded_by foreign key
                if new_id and table == "identity_memories":
                    sql = f"UPDATE {table} SET status = 'SUPERSEDED', superseded_by = ? WHERE id = ?"
                    conn.execute(sql, (new_id, old_id))
                else:
                    sql = f"UPDATE {table} SET status = 'SUPERSEDED' WHERE id = ?"
                    conn.execute(sql, (old_id,))
                conn.commit()
            except sqlite3.Error as e:
                conn.rollback()
                self.logger.error(f"Failed to mark {old_id} as superseded: {e}")
                raise

    def search_fts(self, query: str, limit: int = 20) -> List[Dict[str, Any]]:
        """
        Perform a primitive lexical full-text search via FTS5.
        """
        safe_query = ''.join(c if c.isalnum() else ' ' for c in query)
        safe_query = ' OR '.join(safe_query.split())
        
        if not safe_query.strip():
            return []
            
        sql = """
            SELECT memory_type, memory_id, rank
            FROM fts_index 
            WHERE fts_index MATCH ?
            ORDER BY rank
            LIMIT ?
        """
        try:
            with self._write_lock:
                conn = self._get_conn()
                cursor = conn.cursor()
                cursor.execute(sql, (safe_query, limit))
                return [dict(row) for row in cursor.fetchall()]
        except sqlite3.Error as e:
            self.logger.warning(f"FTS5 Search failed or matched nothing cleanly: {e}")
            return []

    def shutdown(self) -> None:
        """Safely closes connections and checkpoints the WAL to main DB for safe USB ejection."""
        with self._write_lock:
            try:
                if self._conn:
                    # Execute a TRUNCATE checkpoint to ensure all WAL data is safely committed to the main DB
                    self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
                    self._conn.close()
                    self._conn = None
                    self.logger.info("Storage backend safely shut down and WAL checkpointed.")
            except sqlite3.Error as e:
                self.logger.error(f"Error during safe shutdown checkpoint: {e}")

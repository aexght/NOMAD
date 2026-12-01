import os
import tempfile
import sqlite3
import threading
import unittest
from pathlib import Path

from src.memory.storage import StorageBackend

class TestStorageBackend(unittest.TestCase):
    
    def setUp(self):
        # Establish a fresh isolated temp database for each test to avoid test leakage
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp_dir.name) / "nomad_test.db"
        self.storage = StorageBackend(db_path=self.db_path)
        self.storage.initialize_database()

    def tearDown(self):
        self.storage.shutdown()
        self.temp_dir.cleanup()

    def test_database_initialization_and_integrity(self):
        """Test tables are created securely and integrity check succeeds."""
        self.assertTrue(self.db_path.exists())
        self.assertTrue(self.storage.integrity_check())

    def test_insert_and_get(self):
        """Test primitive insert and retrieval of records."""
        data = {
            "id": "conv_001",
            "session_id": "sess_1",
            "timestamp": 1700000000.0,
            "role": "user",
            "content": "Hello Nomad",
            "retention_policy": "infinite",
            "status": "ACTIVE"
        }
        
        inserted_id = self.storage.insert("conversations", data)
        self.assertEqual(inserted_id, "conv_001")
        
        retrieved = self.storage.get_by_id("conversations", "conv_001")
        self.assertIsNotNone(retrieved)
        self.assertEqual(retrieved["content"], "Hello Nomad")
        
    def test_update_and_delete(self):
        """Test partial record updates and hard deletion."""
        data = {"id": "proj_1", "name": "Test Project", "status": "active"}
        self.storage.insert("project_memories", data)
        
        self.storage.update("project_memories", "proj_1", {"status": "completed"})
        retrieved = self.storage.get_by_id("project_memories", "proj_1")
        self.assertEqual(retrieved["status"], "completed")
        
        self.storage.delete("project_memories", "proj_1")
        self.assertIsNone(self.storage.get_by_id("project_memories", "proj_1"))

    def test_lifecycle_superseding(self):
        """Test marking memories as superseded (soft lifecycle transitions)."""
        data_old = {"id": "id_1", "fact_key": "OS", "fact_value": "Windows", "status": "ACTIVE"}
        data_new = {"id": "id_2", "fact_key": "OS", "fact_value": "Linux", "status": "ACTIVE"}
        
        self.storage.insert("identity_memories", data_old)
        self.storage.insert("identity_memories", data_new)
        
        # Link old to new via supersession
        self.storage.mark_superseded("identity_memories", "id_1", "id_2")
        
        updated_old = self.storage.get_by_id("identity_memories", "id_1")
        self.assertEqual(updated_old["status"], "SUPERSEDED")
        self.assertEqual(updated_old["superseded_by"], "id_2")
        
        # New fact remains strictly ACTIVE
        updated_new = self.storage.get_by_id("identity_memories", "id_2")
        self.assertEqual(updated_new["status"], "ACTIVE")

    def test_foreign_key_enforcement(self):
        """Test SQLite strictly enforces foreign key constraints at the database level."""
        data = {
            "id": "epi_1",
            "project_id": "non_existent_project"
        }
        # Attempting to link episodic memory to a non-existent project should crash violently at the DB layer
        with self.assertRaises(sqlite3.IntegrityError):
            self.storage.insert("episodic_memories", data)

    def test_fts5_lexical_search_triggers(self):
        """Test SQLite Triggers automatically insert and delete FTS5 indexes."""
        # Insert a knowledge fact
        self.storage.insert("knowledge_memories", {"id": "k_1", "fact": "SQLite uses B-Trees."})
        
        # It should be immediately available in the FTS search
        results = self.storage.search_fts("SQLite")
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["memory_type"], "knowledge_memories")
        self.assertEqual(results[0]["memory_id"], "k_1")
        
        # Delete the record and ensure the trigger cascade deletes the FTS index
        self.storage.delete("knowledge_memories", "k_1")
        results_after = self.storage.search_fts("SQLite")
        self.assertEqual(len(results_after), 0)

    def test_concurrent_access(self):
        """Test WAL configuration and RLock protect against rapid multi-threading."""
        def hammer_db(index):
            data = {"id": f"th_{index}", "fact": f"Data {index}"}
            self.storage.insert("knowledge_memories", data)
            
        threads = [threading.Thread(target=hammer_db, args=(i,)) for i in range(20)]
        for t in threads: t.start()
        for t in threads: t.join()
        
        # Check if all rows survived without locking errors
        records = self.storage.list_records("knowledge_memories", limit=100)
        self.assertEqual(len(records), 20)

    def test_corrupted_database_handling(self):
        """Test that integrity_check catches actual bit rot or deliberate file tampering."""
        self.storage.shutdown()
        
        # Corrupt the SQLite binary file header deliberately
        with open(self.db_path, "r+b") as f:
            f.write(b"GARBAGE_BYTES_CORRUPTION_SIMULATION")
            
        corrupted_storage = StorageBackend(db_path=self.db_path)
        
        # The integrity check should successfully catch the tampering
        self.assertFalse(corrupted_storage.integrity_check())
        
        # Safely release the file lock for Windows temp cleanup
        corrupted_storage.shutdown()

    def test_portable_path_resolution(self):
        """Test that default paths correctly map inside the memory_data folder relative to the project root."""
        # This tests the empty instantiation fallback logic
        root_storage = StorageBackend()
        self.assertTrue(root_storage.db_path.as_posix().endswith("memory_data/nomad.db"))

if __name__ == "__main__":
    unittest.main()

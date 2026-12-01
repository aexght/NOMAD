import unittest
import tempfile
import time
from pathlib import Path

from src.core.events import EventBus, Event
from src.memory.storage import StorageBackend
from src.memory.memory_manager import MemoryManager, MemoryCandidate, DEFAULT_IMPORTANCE

class TestMemoryManager(unittest.TestCase):
    
    def setUp(self):
        # Isolate memory DB from actual deployment configs
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp_dir.name) / "test_memory_domain.db"
        
        self.storage = StorageBackend(db_path=self.db_path)
        self.storage.initialize_database()
        
        self.event_bus = EventBus()
        # Track events published by Manager
        self.events_published = []
        self.event_bus.subscribe("MEMORY_STORED", self._event_catcher)
        self.event_bus.subscribe("MEMORY_UPDATED", self._event_catcher)
        self.event_bus.subscribe("MEMORY_SUPERSEDED", self._event_catcher)
        self.event_bus.subscribe("MEMORY_DELETED", self._event_catcher)
        
        self.manager = MemoryManager(self.storage, self.event_bus)

    def _event_catcher(self, event: Event):
        self.events_published.append(event)

    def tearDown(self):
        self.storage.shutdown()
        self.temp_dir.cleanup()

    def test_validation_bounds(self):
        """Test rejection of maliciously out-of-bounds memories."""
        c_empty = MemoryCandidate("IDENTITY", content="   ")
        self.assertIsNone(self.manager.process_candidate(c_empty))
        
        c_bad_type = MemoryCandidate("UNKNOWN_TYPE", content="Valid content")
        self.assertIsNone(self.manager.process_candidate(c_bad_type))
        
        c_bad_imp = MemoryCandidate("IDENTITY", content="Valid content", importance=200)
        self.assertIsNone(self.manager.process_candidate(c_bad_imp))
        
        c_bad_conf = MemoryCandidate("IDENTITY", content="Valid content", confidence=1.5)
        self.assertIsNone(self.manager.process_candidate(c_bad_conf))

    def test_default_scoring(self):
        """Test missing importance and confidence values are defaulted securely."""
        c = MemoryCandidate("EPISODIC", content="User launched Nomad.")
        mem_id = self.manager.process_candidate(c)
        self.assertIsNotNone(mem_id)
        
        mem = self.manager.get_memory("EPISODIC", mem_id)
        self.assertEqual(mem["importance"], DEFAULT_IMPORTANCE["EPISODIC"])
        self.assertEqual(mem["confidence"], 0.8) # DEFAULT_CONFIDENCE

    def test_duplicate_detection_and_reinforcement(self):
        """Test identical memory entries trigger confidence bumps instead of bloat."""
        c1 = MemoryCandidate("KNOWLEDGE", content="Water is H2O", confidence=0.5, importance=50)
        id1 = self.manager.process_candidate(c1)
        
        c2 = MemoryCandidate("KNOWLEDGE", content="Water is H2O", confidence=0.5, importance=50)
        id2 = self.manager.process_candidate(c2)
        
        # IDs should match because it bypassed insert and triggered reinforce
        self.assertEqual(id1, id2)
        
        mem = self.manager.get_memory("KNOWLEDGE", id1)
        # 0.5 + 0.05
        self.assertAlmostEqual(mem["confidence"], 0.55)
        # 50 + 2
        self.assertEqual(mem["importance"], 52)
        
        # Verify event was updated, not stored again
        events = [e.event_name for e in self.events_published]
        self.assertEqual(events, ["MEMORY_STORED", "MEMORY_UPDATED"])

    def test_supersession_mechanics(self):
        """Test replacing an IDENTITY key soft-deletes the old one to SUPERSEDED."""
        c_old = MemoryCandidate("IDENTITY", fact_key="OS", content="Windows", confidence=0.9, importance=90)
        id_old = self.manager.process_candidate(c_old)
        
        c_new = MemoryCandidate("IDENTITY", fact_key="OS", content="Linux", confidence=0.9, importance=90)
        id_new = self.manager.process_candidate(c_new)
        
        self.assertNotEqual(id_old, id_new)
        
        mem_old = self.manager.get_memory("IDENTITY", id_old)
        self.assertEqual(mem_old["status"], "SUPERSEDED")
        self.assertEqual(mem_old["superseded_by"], id_new)
        
        # Check event bus
        events = [e.event_name for e in self.events_published]
        self.assertIn("MEMORY_SUPERSEDED", events)

    def test_lifecycle_operations(self):
        """Test archive, delete, restore user controls."""
        c = MemoryCandidate("KNOWLEDGE", content="Earth is round.")
        mem_id = self.manager.process_candidate(c)
        
        self.manager.delete_memory("KNOWLEDGE", mem_id)
        mem = self.manager.get_memory("KNOWLEDGE", mem_id)
        self.assertEqual(mem["status"], "DELETED")
        
        self.manager.restore_memory("KNOWLEDGE", mem_id)
        mem_restored = self.manager.get_memory("KNOWLEDGE", mem_id)
        self.assertEqual(mem_restored["status"], "ACTIVE")

    def test_retrieval_scoring_and_recency(self):
        """Test that the complex math model accurately surfaces correct memories."""
        self.manager.process_candidate(MemoryCandidate("KNOWLEDGE", content="Python is a programming language.", importance=90, confidence=1.0))
        self.manager.process_candidate(MemoryCandidate("KNOWLEDGE", content="Python is a large snake.", importance=10, confidence=0.2))
        
        # The lexical search will match both, but the math score should rank the programming language higher
        # due to importance and confidence weights.
        results = self.manager.retrieve("Python")
        self.assertTrue(len(results) > 0)
        
        best_match = results[0]
        self.assertEqual(best_match.memory["fact"], "Python is a programming language.")
        # Ensure reasoning payload is intact for prompting layer
        self.assertTrue("lexical" in best_match.reasoning)
        self.assertTrue("importance_normalized" in best_match.reasoning)
        self.assertTrue("decay" in best_match.reasoning)

    def test_project_relevance(self):
        """Test project ID bonuses explicitly shift retrieval sorting."""
        # Create a valid project first to satisfy the SQLite foreign key constraint
        p_id = self.manager.process_candidate(MemoryCandidate("PROJECT", content="Project Nomad", importance=80))
        
        self.manager.process_candidate(MemoryCandidate("EPISODIC", content="Setup test db", project_id=p_id, importance=50))
        self.manager.process_candidate(MemoryCandidate("EPISODIC", content="Setup external db", project_id=p_id, importance=50))
        
        # Even with vague lexical search, providing the active project id boosts rank
        results = self.manager.retrieve("Setup", active_project_id=p_id)
        self.assertEqual(results[0].memory["project_id"], p_id)
        self.assertEqual(results[0].reasoning["project_bonus"], 1.0)

    def test_normalization_and_scoring_bounds(self):
        """Prove that importance cannot dominate the score and max score stays sensible."""
        c1 = MemoryCandidate("KNOWLEDGE", content="Max Memory", importance=100, confidence=1.0)
        id1 = self.manager.process_candidate(c1)
        
        c2 = MemoryCandidate("KNOWLEDGE", content="Mid Memory", importance=50, confidence=1.0)
        id2 = self.manager.process_candidate(c2)
        
        results = self.manager.retrieve("Memory")
        self.assertEqual(len(results), 2)
        
        r1 = next(r for r in results if r.memory["id"] == id1)
        r2 = next(r for r in results if r.memory["id"] == id2)
        
        # 1. Importance is normalized exactly to 1.0 and 0.5
        self.assertAlmostEqual(r1.reasoning["importance_normalized"], 1.0)
        self.assertAlmostEqual(r2.reasoning["importance_normalized"], 0.5)
        
        # 2. Score must not exceed expected bounds (~0.9 depending on exact sum, definitely <= 1.0)
        self.assertTrue(r1.score <= 1.0)
        self.assertTrue(r2.score <= 1.0)
        
        # 3. Max memory should score higher than mid memory solely due to normalized importance
        self.assertTrue(r1.score > r2.score)

    def test_storage_failure_handling(self):
        """Test candidate processing handles sudden database disconnects without catastrophic UI failure."""
        def fake_insert(*args, **kwargs):
            raise Exception("Simulated DB Failure")
            
        self.storage.insert = fake_insert
        c = MemoryCandidate("KNOWLEDGE", content="Test")
        result = self.manager.process_candidate(c)
        self.assertIsNone(result) # Should safely degrade to None instead of crashing application

if __name__ == "__main__":
    unittest.main()

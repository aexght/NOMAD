import os
import unittest
import time
import shutil
from pathlib import Path

from src.ai.llm import LLMInterface
from src.ai.providers.llama_cpp import LlamaCppProvider
from src.ai.prompt_manager import PromptManager
from src.ai.conversation import ConversationService
from src.memory.storage import StorageBackend
from src.memory.memory_manager import MemoryManager
from src.memory.extractor import MemoryExtractor
from src.core.events import EventBus
from src.core.config import ConfigManager

class TestEndToEndMemory(unittest.TestCase):
    """
    Validates the complete memory lifecycle with the real local model.
    Only runs if NOMAD_RUN_LLM_TESTS=1.
    """
    
    @classmethod
    def setUpClass(cls):
        cls.run_tests = os.environ.get("NOMAD_RUN_LLM_TESTS") == "1"
        if not cls.run_tests:
            raise unittest.SkipTest("Skipping real E2E memory tests. Set NOMAD_RUN_LLM_TESTS=1 to run.")

        import uuid
        cls.db_path = Path(f"tests/temp_e2e_db_{uuid.uuid4().hex[:8]}.sqlite")
        
    def setUp(self):
        # We start with a fresh DB for the E2E flow
        if self.db_path.exists():
            self.db_path.unlink()
            
    def tearDown(self):
        if self.db_path.exists():
            try:
                self.db_path.unlink()
            except PermissionError:
                pass

    def build_system(self):
        """Constructs the full production graph."""
        config = ConfigManager()
        config.reset_to_defaults()
        config.set("memory.extraction.enabled", True)
        
        event_bus = EventBus()
        storage = StorageBackend(db_path=str(self.db_path))
        storage.initialize_database()
        
        memory_manager = MemoryManager(storage, event_bus)
        
        model_path = config.get("ai.model", "models/Qwen3-4B-Q4_K_M.gguf")
        provider = LlamaCppProvider(model_path=model_path)
        llm = LLMInterface(provider)
        
        extractor = MemoryExtractor(llm, memory_manager, event_bus)
        prompt_manager = PromptManager(system_instruction="You are Nomad, a helpful concise AI.")
        
        conversation = ConversationService(
            llm=llm,
            prompt_manager=prompt_manager,
            config=config,
            extractor=extractor,
            memory_manager=memory_manager
        )
        return llm, extractor, conversation, storage

    def test_e2e_memory_lifecycle(self):
        # --- PROCESS A: Store Memory ---
        llm, extractor, conversation, storage = self.build_system()
        extractor.start()
        
        try:
            # User explicitly provides an identity fact
            user_msg = "My name is Alex and I prefer dark interfaces."
            
            # Generate response (streams out)
            reply = ""
            for chunk in conversation.generate_reply(user_msg, stream=True):
                reply += chunk
            
            self.assertTrue(len(reply) > 0)
            
            # Wait for background extraction to complete
            start_wait = time.time()
            found = False
            while time.time() - start_wait < 120:
                # Direct check across identity and episodic tables for debugging
                results = []
                try:
                    with storage._write_lock:
                        conn = storage._get_conn()
                        results = conn.execute("SELECT content FROM fts_index").fetchall()
                    
                    all_content = []
                    for row in results:
                        if isinstance(row, dict):
                            all_content.append(row.get("content", "").lower())
                        elif hasattr(row, "keys"): # sqlite3.Row
                            all_content.append(row["content"].lower())
                        else:
                            all_content.append(row[0].lower())
                    
                    for content in all_content:
                        if "alex" in content or "dark" in content:
                            found = True
                            break
                except Exception as e:
                    print(f"ERROR IN DB POLL: {e}")
                
                if found:
                    break
                time.sleep(2)
                
            self.assertTrue(found, f"Memory not found. DB contained: {all_content if 'all_content' in locals() else 'unknown'}")
            
        finally:
            print("Stopping extractor...")
            extractor.stop()
            print("Extractor stopped. Shutting down LLM...")
            llm.shutdown()
            print("LLM shut down. Shutting down storage...")
            storage.shutdown()
            print("Storage shut down.")
            
        # --- PROCESS B: Retrieve Memory ---
        llm2, extractor2, conversation2, storage2 = self.build_system()
        extractor2.start()
        
        try:
            # We ask a question that requires the memory
            user_msg2 = "What interface style do you think I'd prefer? And what is my name?"
            reply2 = ""
            for chunk in conversation2.generate_reply(user_msg2, stream=True):
                reply2 += chunk
                
            # Verification: The response MUST contain 'Alex' and 'dark'
            # because the MemoryManager retrieved it and injected it into the PromptManager.
            self.assertIn("Alex", reply2)
            self.assertIn("dark", reply2.lower())
            
        finally:
            extractor2.stop()
            llm2.shutdown()
            storage2.shutdown()

if __name__ == "__main__":
    unittest.main()

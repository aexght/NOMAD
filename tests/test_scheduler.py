import unittest
import threading
import time
from unittest.mock import MagicMock
import queue

from src.ai.llm import LLMInterface, PriorityLock, GenerationResult
from src.ai.conversation import ConversationService
from src.memory.extractor import MemoryExtractor

class MockProvider:
    def __init__(self):
        self.calls = []
        self.lock = threading.Lock()
        
    def is_available(self):
        return True
        
    def generate(self, prompt, system_prompt="", options=None):
        with self.lock:
            self.calls.append(("generate", prompt))
        time.sleep(0.5)
        return GenerationResult(text="extracted", success=True)
        
    def generate_stream(self, prompt, system_prompt="", options=None):
        with self.lock:
            self.calls.append(("stream", prompt))
        time.sleep(0.2)
        yield "chunk1"
        time.sleep(0.2)
        yield "chunk2"
        
    def shutdown(self):
        pass


class TestPriorityLock(unittest.TestCase):
    def test_priority_queueing(self):
        plock = PriorityLock()
        execution_order = []
        
        def low_task(id):
            plock.acquire("LOW")
            try:
                execution_order.append(f"LOW_{id}")
                time.sleep(0.3)
            finally:
                plock.release()

        def high_task(id):
            plock.acquire("HIGH")
            try:
                execution_order.append(f"HIGH_{id}")
                time.sleep(0.3)
            finally:
                plock.release()

        plock.acquire("HIGH")
        
        t1 = threading.Thread(target=low_task, args=(1,))
        t2 = threading.Thread(target=low_task, args=(2,))
        t3 = threading.Thread(target=high_task, args=(1,))
        t4 = threading.Thread(target=high_task, args=(2,))
        
        t1.start()
        t2.start()
        time.sleep(0.1)
        t3.start()
        t4.start()
        time.sleep(0.1)
        
        plock.release()
        
        t1.join()
        t2.join()
        t3.join()
        t4.join()
        
        self.assertTrue(execution_order[0].startswith("HIGH_"))
        self.assertTrue(execution_order[1].startswith("HIGH_"))
        self.assertTrue(execution_order[2].startswith("LOW_"))
        self.assertTrue(execution_order[3].startswith("LOW_"))

class TestSchedulerEndToEnd(unittest.TestCase):
    def test_scheduler_e2e(self):
        provider = MockProvider()
        llm = LLMInterface(provider)
        
        event_bus = MagicMock()
        extractor = MemoryExtractor(llm, MagicMock(), event_bus)
        extractor.start()
        
        with llm._get_context("HIGH"):
            extractor.submit([{"role": "user", "content": "Extract2"}], "sess2")
            
            conv_thread = threading.Thread(
                target=lambda: list(llm.generate_stream("ConvPrompt"))
            )
            conv_thread.start()
            for _ in range(50):
                if llm._plock._waiting_high > 0:
                    break
                time.sleep(0.01)
            
        conv_thread.join()
        
        # Stop extractor gracefully
        import src.memory.extractor as ext
        extractor._running = False
        extractor._queue.put(ext._SENTINEL)
        if extractor._worker:
            extractor._worker.join()
        
        self.assertEqual(provider.calls[0][0], "stream", "Conversation should run before Extraction!")
        self.assertEqual(provider.calls[1][0], "generate", "Extraction runs second.")

class TestCoalescing(unittest.TestCase):
    def test_coalescing(self):
        llm = LLMInterface(MockProvider())
        extractor = MemoryExtractor(llm, MagicMock(), MagicMock())
        # DO NOT start worker, inspect queue directly
        
        extractor._running = True # cheat the check
        extractor.submit([{"role": "user", "content": "1"}], "sess1")
        extractor.submit([{"role": "user", "content": "2"}], "sess1")
        extractor.submit([{"role": "user", "content": "3"}], "sess2")
        extractor.submit([{"role": "user", "content": "4"}], "sess1")
        
        q = list(extractor._queue.queue)
        self.assertEqual(len(q), 2)
        
        self.assertEqual(q[0].session_id, "sess2")
        self.assertEqual(q[0].conversation_turns[0]["content"], "3")
        
        self.assertEqual(q[1].session_id, "sess1")
        self.assertEqual(q[1].conversation_turns[0]["content"], "4")

if __name__ == '__main__':
    unittest.main()

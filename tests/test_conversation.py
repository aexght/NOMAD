import unittest
from unittest.mock import MagicMock

from src.ai.conversation import ConversationService
from src.ai.prompt_manager import PromptManager
from src.core.config import ConfigManager
from src.ai.llm import LLMInterface, GenerationResult, GenerationOptions

class MockLLMForConversation:
    def generate_stream(self, prompt, system_prompt, options):
        yield "Hello "
        yield "World"
        
    def generate(self, prompt, system_prompt, options):
        return GenerationResult(text="Hello World", success=True)
        
    def is_available(self):
        return True

class TestConversationService(unittest.TestCase):
    def setUp(self):
        self.config = ConfigManager()
        self.config.reset_to_defaults()
        self.prompt_manager = PromptManager()
        self.mock_llm = MagicMock(spec=LLMInterface)
        self.mock_llm.generate_stream.return_value = ["Hello ", "World"]
        self.mock_llm.is_available.return_value = True
        self.extractor = MagicMock()
        
        self.service = ConversationService(
            llm=self.mock_llm,
            prompt_manager=self.prompt_manager,
            config=self.config,
            extractor=self.extractor
        )
        
    def test_generate_reply_streams_output(self):
        chunks = list(self.service.generate_reply("Tell me something", stream=True))
        self.assertEqual(chunks, ["Hello ", "World"])
        self.assertEqual(len(self.service.history), 2)
        self.assertEqual(self.service.history[-1]["role"], "assistant")
        self.assertEqual(self.service.history[-1]["content"], "Hello World")
        
    def test_extraction_not_queued_if_disabled(self):
        self.config.set("memory.extraction.enabled", False)
        self.config.set("speech.voice_mode.enabled", False)
        list(self.service.generate_reply("Tell me something", stream=True))
        self.extractor.submit.assert_not_called()
        
    def test_extraction_queued_if_enabled(self):
        self.config.set("memory.extraction.enabled", True)
        self.config.set("speech.voice_mode.enabled", False)
        list(self.service.generate_reply("Tell me something", stream=True))
        self.extractor.submit.assert_called_once()
        
if __name__ == "__main__":
    unittest.main()

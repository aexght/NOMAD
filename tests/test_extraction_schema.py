import unittest
import json
from src.memory.extraction_schema import ExtractionParser, ExtractionResult

class TestExtractionSchema(unittest.TestCase):
    
    def test_zero_memory_transient_spam(self):
        """Test that the parser explicitly handles 'worth_remembering: false' correctly."""
        json_payload = '''
        {
            "worth_remembering": false,
            "reasoning": "The user just said hello. No long term value.",
            "memories": [
                {
                    "memory_type": "EPISODIC",
                    "content": "User said hello."
                }
            ]
        }
        '''
        # Even if the LLM hallucinates an array while saying false, it should be ignored.
        result = ExtractionParser.parse_json(json_payload)
        
        self.assertIsNotNone(result)
        self.assertFalse(result.worth_remembering)
        self.assertEqual(len(result.memories), 0)
        
        # Verify conversion to candidates correctly yields 0 candidates.
        candidates = result.to_candidates(source_id="conv_1")
        self.assertEqual(len(candidates), 0)

    def test_valid_memory_extraction(self):
        """Test successful parsing of valid JSON into candidates."""
        json_payload = '''
        {
            "worth_remembering": true,
            "reasoning": "User revealed their preferred operating system.",
            "memories": [
                {
                    "memory_type": "IDENTITY",
                    "content": "Prefers Linux.",
                    "importance": 95,
                    "confidence": 0.99,
                    "reasoning": "Explicit statement.",
                    "fact_key": "OS"
                }
            ]
        }
        '''
        result = ExtractionParser.parse_json(json_payload)
        
        self.assertIsNotNone(result)
        self.assertTrue(result.worth_remembering)
        self.assertEqual(len(result.memories), 1)
        
        candidates = result.to_candidates(source_id="conv_1")
        self.assertEqual(len(candidates), 1)
        self.assertEqual(candidates[0].memory_type, "IDENTITY")
        self.assertEqual(candidates[0].fact_key, "OS")

    def test_invalid_memory_type_skipping(self):
        """Test that unknown/hallucinated memory types are skipped while valid ones pass."""
        json_payload = '''
        {
            "worth_remembering": true,
            "reasoning": "Various facts.",
            "memories": [
                {
                    "memory_type": "KNOWLEDGE",
                    "content": "Python is a language."
                },
                {
                    "memory_type": "HALLUCINATED_TYPE",
                    "content": "This should be dropped."
                }
            ]
        }
        '''
        result = ExtractionParser.parse_json(json_payload)
        self.assertEqual(len(result.memories), 1)
        self.assertEqual(result.memories[0].memory_type, "KNOWLEDGE")

    def test_malformed_json_graceful_failure(self):
        """Test that raw garbage doesn't crash the parser."""
        bad_payload = "THIS IS NOT JSON"
        result = ExtractionParser.parse_json(bad_payload)
        self.assertIsNone(result)
        
    def test_markdown_code_block_stripping(self):
        """Test that Markdown formatting hallucinions are stripped safely."""
        json_payload = '''```json
        {
            "worth_remembering": false,
            "reasoning": "Just saying okay."
        }
        ```'''
        result = ExtractionParser.parse_json(json_payload)
        self.assertIsNotNone(result)
        self.assertFalse(result.worth_remembering)

if __name__ == "__main__":
    unittest.main()

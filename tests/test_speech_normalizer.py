"""
Unit and regression tests for speech-text normalization.
Sprint 4AA.1 TTS Normalization validation suite.
"""

import unittest
from src.speech.tts_normalizer import normalize_for_speech


class TestSpeechNormalizer(unittest.TestCase):
    """Test suite ensuring visual markdown syntax is stripped before TTS synthesis."""

    def test_bold_asterisks_stripped(self):
        """Bold asterisks should be stripped without removing words."""
        raw = "Nomad uses a **streaming pipeline** for low latency."
        expected = "Nomad uses a streaming pipeline for low latency."
        self.assertEqual(normalize_for_speech(raw), expected)

    def test_italic_asterisks_stripped(self):
        """Italic single asterisks should be stripped."""
        raw = "This is *very important* context."
        expected = "This is very important context."
        self.assertEqual(normalize_for_speech(raw), expected)

    def test_bold_italic_asterisks_stripped(self):
        """Triple asterisks (bold + italic) should be stripped."""
        raw = "This is ***critical*** to understand."
        expected = "This is critical to understand."
        self.assertEqual(normalize_for_speech(raw), expected)

    def test_split_delimiters_across_chunks(self):
        """Delimiters split across streaming sentence boundaries must be handled safely."""
        chunk1 = "**First part of sentence."
        chunk2 = "Second part of sentence.**"
        self.assertEqual(normalize_for_speech(chunk1), "First part of sentence.")
        self.assertEqual(normalize_for_speech(chunk2), "Second part of sentence.")

    def test_orphan_asterisks_handled(self):
        """Orphan consecutive asterisks should be stripped."""
        raw = "Here are extra asterisks: ** and *** and ****."
        clean = normalize_for_speech(raw)
        self.assertNotIn("*", clean)

    def test_math_multiplication_preserved(self):
        """Math multiplication (e.g. 2 * 3) should be converted to 'times', not stripped or spoken as 'asterisk'."""
        raw = "Calculate 2 * 3 = 6."
        expected = "Calculate 2 times 3 = 6."
        self.assertEqual(normalize_for_speech(raw), expected)

        raw_vars = "The area is x * y."
        expected_vars = "The area is x times y."
        self.assertEqual(normalize_for_speech(raw_vars), expected_vars)

    def test_inline_code_and_identifiers(self):
        """Backticks should be stripped while preserving variable names and snake_case."""
        raw = "Check the value of `user_session_id` in Python."
        expected = "Check the value of user_session_id in Python."
        self.assertEqual(normalize_for_speech(raw), expected)

    def test_code_blocks_stripped(self):
        """Fenced code blocks should preserve the content without backticks."""
        raw = "Here is the code:\n```python\nresult = compute()\n```"
        expected = "Here is the code: result = compute()"
        self.assertEqual(normalize_for_speech(raw), expected)

    def test_markdown_headers_stripped(self):
        """Headers with # symbols should have hashes stripped."""
        raw = "### System Diagnostics\n## CPU Status\n# RAM"
        expected = "System Diagnostics CPU Status RAM"
        self.assertEqual(normalize_for_speech(raw), expected)

    def test_markdown_bullets_stripped(self):
        """Unordered list bullets should have bullet markers stripped."""
        raw = "* Point one\n* Point two\n- Point three"
        expected = "Point one Point two Point three"
        self.assertEqual(normalize_for_speech(raw), expected)

    def test_markdown_links_and_images(self):
        """Links [text](url) should keep anchor text and drop URLs."""
        raw = "Refer to the [documentation](https://example.com/docs) for details."
        expected = "Refer to the documentation for details."
        self.assertEqual(normalize_for_speech(raw), expected)

    def test_blockquotes_stripped(self):
        """Blockquote > markers should be stripped."""
        raw = "> Nomad is designed to be fully offline."
        expected = "Nomad is designed to be fully offline."
        self.assertEqual(normalize_for_speech(raw), expected)

    def test_plain_text_untouched(self):
        """Normal text without markdown should pass through unchanged."""
        raw = "Hello Alex, how can I help you today?"
        self.assertEqual(normalize_for_speech(raw), raw)

    def test_em_dash_and_ellipsis_normalized(self):
        """Em dashes and ellipses should be converted to clean speech pauses to prevent phonemizer mismatches."""
        raw = "Hello Alex—are you there... I thought so!?"
        clean = normalize_for_speech(raw)
        self.assertNotIn("—", clean)
        self.assertNotIn("...", clean)
        self.assertNotIn("!?", clean)
        self.assertIn("Hello Alex, are you there, I thought so?", clean)

    def test_smart_quotes_normalized(self):
        """Smart quotes should be converted to standard ASCII quotes."""
        raw = "“Nomad” is ‘ready’."
        clean = normalize_for_speech(raw)
        self.assertEqual(clean, '"Nomad" is \'ready\'.')

    def test_kokoro_phonemizer_no_asterisk_spoken(self):
        """Integration check: Kokoro phonemizer must not produce the asterisk phoneme for normalized text."""
        try:
            from kokoro_onnx.tokenizer import Tokenizer
            tokenizer = Tokenizer()
            raw = "Nomad uses a **streaming pipeline**."
            clean = normalize_for_speech(raw)
            phonemes = tokenizer.phonemize(clean)
            # Unicode IPA /ˈæstɚˌɪsk/ contains '\u02c8\xe6st'
            self.assertNotIn("\u02c8\xe6st", phonemes)
            self.assertNotIn("ast", phonemes)
        except ImportError:
            self.skipTest("kokoro_onnx not installed in test environment")


if __name__ == "__main__":
    unittest.main()

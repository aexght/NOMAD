"""
Speech Text Normalizer Module

Responsibility: Normalizes text strings before TTS synthesis.
Strips visual Markdown formatting (such as bold/italic asterisks, headers, backticks, links)
while preserving spoken content, variable identifiers, punctuation, and mathematical operators.
Ensures that offline neural TTS (Kokoro/espeak-ng) does not literally speak "asterisk asterisk"
or produce phonemizer word-count mismatch warnings.
"""

import re

# Explicit allowlist of nonverbal stage directions and vocal gestures.
# These represent physical/emotional actions (e.g. *giggles*, *laughs lightly*)
# which should not be spoken literally by the TTS engine, but replaced by natural pauses or punctuation.
KNOWN_STAGE_DIRECTIONS = [
    # Laughs & Giggles
    r"giggles?",
    r"giggling",
    r"laughs?\s+(?:lightly|softly|quietly|happily|heartily)",
    r"laughs?",
    r"laughing",
    r"chuckles?",
    r"chuckling",
    r"snickers?",
    # Gasps & Breaths
    r"gasps?\s+in\s+delight",
    r"gasps?\s+(?:softly|lightly)",
    r"gasps?",
    r"gasping",
    r"sighs?\s+(?:softly|happily|wistfully)?",
    r"sighing",
    r"takes?\s+a\s+deep\s+breath",
    r"takes?\s+a\s+breath",
    # Smiles & Grins
    r"smiles?\s+(?:warmly|softly|gently|brightly|sweetly)",
    r"smiles?",
    r"smiling",
    r"grinning?\s+widely",
    r"grins?",
    r"grinning",
    r"beams?",
    # Vocal gestures & hesitations
    r"shhh*",
    r"shh*",
    r"shush(?:es)?",
    r"whispers?\s+(?:softly|gently)?",
    r"whispering",
    r"winks?\s+(?:playfully)?",
    r"winking",
    r"blushes?",
    r"blushing",
    r"pauses?",
    r"clears?\s+throat",
    r"ahem",
    r"nods?",
    r"nodding",
    r"waves?",
    r"waving",
]

_STAGE_DIR_PATTERN = re.compile(
    r'(?i)(?:[\*\[\(])\s*(?:' + '|'.join(KNOWN_STAGE_DIRECTIONS) + r')\s*(?:[\*\]\)])'
)


def normalize_for_speech(text: str) -> str:
    """
    Sanitizes a text string for neural TTS synthesis.
    
    Rules:
    - Replaces recognized nonverbal stage directions (*giggles*, *laughs lightly*) with natural pauses.
    - Preserves legitimate textual emphasis (*really*, *not*) by stripping outer asterisks without dropping the word.
    - Strips bold/italic markers (**text**, *text*, ***text***) without reading "asterisk".
    - Strips markdown headers (# Header -> Header).
    - Strips blockquotes (> quote -> quote).
    - Strips bullet points (* item -> item, - item -> item).
    - Preserves code identifiers and snake_case inside backticks (`snake_case` -> snake_case).
    - Converts markdown links [text](url) -> text (drops URL).
    - Preserves mathematical multiplication: 2 * 3 -> 2 times 3, x * y -> x times y.
    - Handles split delimiters across streaming chunk boundaries (**part -> part, part** -> part).
    - Normalizes em dashes (—) and en dashes (–) into natural pauses.
    - Normalizes ellipses (...) and clustered punctuation (???, !!!) to prevent phonemizer count mismatches.
    - Strips orphan/consecutive formatting symbols.
    - Normalizes excessive whitespace.
    """
    if not text:
        return ""

    # 0. Recognized nonverbal stage directions -> natural pause (comma)
    text = _STAGE_DIR_PATTERN.sub(', ', text)

    # 1. Code blocks: ```python ... ``` -> content
    text = re.sub(r'```(?:[a-zA-Z0-9_-]+)?\n?(.*?)\n?```', r'\1', text, flags=re.DOTALL)

    # 2. Inline code backticks: `variable_name` -> variable_name
    text = re.sub(r'`([^`]+)`', r'\1', text)

    # 3. Markdown links and images: [text](url) -> text, ![alt](url) -> alt
    text = re.sub(r'!\[([^\]]*)\]\([^)]+\)', r'\1', text)
    text = re.sub(r'\[([^\]]+)\]\([^)]+\)', r'\1', text)

    # 4. Markdown headers: # Header -> Header
    text = re.sub(r'(?m)^#{1,6}\s+', '', text)

    # 5. Blockquotes: > quote -> quote
    text = re.sub(r'(?m)^>\s+', '', text)

    # 6. Unordered bullet points at line start: * item or - item or + item -> item
    text = re.sub(r'(?m)^[\*\-\+]\s+', '', text)

    # 7. Mathematical multiplication: 2 * 3 -> 2 times 3, x * y -> x times y
    text = re.sub(r'(\d+)\s*\*\s*(\d+)', r'\1 times \2', text)
    text = re.sub(r'\b([a-zA-Z])\s*\*\s*([a-zA-Z0-9])\b', r'\1 times \2', text)

    # 8. Paired Bold & Italic markdown: ***text***, **text**, *text*
    text = re.sub(r'\*\*\*(.*?)\*\*\*', r'\1', text)
    text = re.sub(r'\*\*(.*?)\*\*', r'\1', text)
    text = re.sub(r'(?<!\w)\*(.*?)\*(?!\w)', r'\1', text)

    # 9. Underscores: __bold__, _italic_ (preserve snake_case inside words like foo_bar)
    text = re.sub(r'___(.*?)___', r'\1', text)
    text = re.sub(r'__(.*?)__', r'\1', text)
    text = re.sub(r'(?<!\w)_(.*?)_(?!\w)', r'\1', text)

    # 10. Strikethrough: ~~text~~ -> text
    text = re.sub(r'~~(.*?)~~', r'\1', text)

    # 11. Em dashes and en dashes -> natural pause (comma or space) to prevent phonemizer word mismatch
    text = re.sub(r'[\u2014\u2013]', ', ', text)

    # 12. Smart quotes -> standard quotes
    text = text.replace('\u201c', '"').replace('\u201d', '"')
    text = text.replace('\u2018', "'").replace('\u2019', "'")

    # 13. Ellipsis -> comma pause
    text = re.sub(r'[\u2026]|\.{3,}', ', ', text)

    # 14. Punctuation clusters (e.g. "?!", "!!", "??", "!?") -> single mark
    text = re.sub(r'\?!|!\?', '?', text)
    text = re.sub(r'([!?])\1+', r'\1', text)

    # 15. Handle split / orphan delimiters spanning streaming chunk boundaries
    text = re.sub(r'^\s*[*_]{1,3}(?!\s)', '', text)
    text = re.sub(r'(?<!\s)[*_]{1,3}\s*$', '', text)
    text = re.sub(r'\*{2,}', '', text)
    text = re.sub(r'(?<!\d)\s*\*\s*(?!\d)', ' ', text)

    # 16. Remove dangling hyphens surrounded by whitespace
    text = re.sub(r'\s+-\s+', ', ', text)

    # 17. Clean up redundant/leading commas from normalized stage directions or punctuation
    text = re.sub(r'\s+,\s*', ', ', text)
    text = re.sub(r'\s*,\s*,+', ', ', text)
    text = re.sub(r'([.!?])\s*,\s*', r'\1 ', text)
    text = re.sub(r'^\s*,\s*', '', text)

    # 18. Collapse multiple whitespace into single space
    return re.sub(r'\s+', ' ', text).strip()

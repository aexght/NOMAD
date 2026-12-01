import re
import random
from typing import Optional, Tuple

class GreetingIntentDetector:
    """
    Lightweight deterministic detector for simple greetings.
    Avoids classifying sentences like "this is a high quality image" as greetings.
    """
    
    # Exact phrase matches or very simple intent matches
    INTENT_MAP = {
        "hi": ["hi", "hiya"],
        "hello": ["hello", "hello there"],
        "hey": [
            "hey", "hey there",
            "hey nomad", "hi nomad", "hello nomad"
        ],
        "good_morning": ["good morning", "morning"],
        "good_afternoon": ["good afternoon", "afternoon"],
        "good_evening": ["good evening", "evening"]
    }
    
    RESPONSE_POOL = {
        "hi": [
            "Hey! What's up?",
            "Hey! I'm right here.",
            "Hi! What are we working on today?",
            "Hey there!",
            "Hi! What's on your mind?"
        ],
        "hello": [
            "Hey hello! Good to hear from you.",
            "Hey! What are we getting into today?",
            "Hello! I'm all ears.",
            "Hey there! What's up?",
            "Hello hello! How's it going?"
        ],
        "hey": [
            "Hey there!",
            "Hey! What's going on?",
            "Right here! What's up?",
            "Hey, ready whenever you are!",
            "Hey! What are we up to?"
        ],
        "good_morning": [
            "Good morning! Hope you slept well.",
            "Morning! Grabbed your coffee yet?",
            "Morning! Ready to crush it today."
        ],
        "good_afternoon": [
            "Good afternoon! How's your day treating you?",
            "Hey, good afternoon! Taking a quick break?",
            "Good afternoon! What are we tackling next?"
        ],
        "good_evening": [
            "Good evening! Time to unwind or still cooking up projects?",
            "Hey, good evening! How was your day?",
            "Evening! Ready to relax or work on something fun?"
        ]
    }
    
    MOOD_MAP = {
        "hi": "CONTENT",
        "hello": "CONTENT",
        "hey": "HAPPY",
        "good_morning": "CONTENT",
        "good_afternoon": "CONTENT",
        "good_evening": "CONTENT"
    }

    def __init__(self):
        self._last_responses = {intent: None for intent in self.RESPONSE_POOL.keys()}

    def detect_greeting(self, text: str) -> Tuple[Optional[str], bool]:
        """
        Returns (intent, has_extra_content).
        intent: The greeting intent key (e.g. 'hi', 'good_morning') or None.
        has_extra_content: True if the text contains a question/content after the greeting.
        """
        norm = text.lower().strip()
        norm_clean = re.sub(r'[^\w\s]', '', norm).strip()
        
        # Check exact matches first
        for intent, phrases in self.INTENT_MAP.items():
            if norm_clean in phrases:
                return intent, False
                
        # Check if it starts with a greeting + extra content
        # We must be careful not to trigger on words that just start with the letters.
        # e.g., "high quality" starts with "hi", but not the word "hi ".
        for intent, phrases in self.INTENT_MAP.items():
            for phrase in phrases:
                if norm_clean.startswith(phrase + " "):
                    return intent, True
                    
        return None, False

    def get_response(self, intent: str) -> Tuple[str, str]:
        """Returns (response_text, mood_string). Avoids consecutive identical responses."""
        pool = self.RESPONSE_POOL.get(intent, ["Hello."])
        mood = self.MOOD_MAP.get(intent, "NEUTRAL")
        
        if len(pool) > 1:
            candidates = [r for r in pool if r != self._last_responses[intent]]
            choice = random.choice(candidates)
        else:
            choice = pool[0]
            
        self._last_responses[intent] = choice
        return choice, mood

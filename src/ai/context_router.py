import re
from enum import Enum, auto


class Route(Enum):
    USER_IDENTITY = auto()
    REALTIME_TOOL = auto()
    KNOWLEDGE = auto()
    USER_MEMORY = auto()
    HYBRID = auto()
    NONE = auto()


class ContextRouter:
    """
    Lightweight deterministic router to decide which context source to query.
    Enables instant direct bypass of Qwen for deterministic requests.
    """
    def __init__(self):
        # 1. Patterns for User & Assistant Identity
        self.identity_patterns = [
            r"\bwho are you\b", r"\bwhat is your name\b", r"\bwhat's your name\b",
            r"\bwhat should i call you\b", r"\bare you nomad\b",
            r"\byour name\b",
            r"\bwhat is my name\b", r"\bwhat's my name\b", r"\bwho am i\b",
            r"\bdo you know my name\b", r"\bmy name\b",
            r"\bwhat is my nickname\b", r"\bwhat's my nickname\b", r"\bmy nickname\b",
            r"\bdo you know my nickname\b",
            r"\bwhat are my projects\b", r"\bwhat project am i working on\b",
            r"\bactive projects\b", r"\bmy active projects\b",
            r"\bmy preferences\b", r"\bmy speaking style\b"
        ]

        # 2. Patterns for Realtime Tools (System info, temporal)
        self.tool_patterns = [
            r"\bwhat time\b", r"\btime is it\b", r"\bcurrent time\b",
            r"\bwhat date\b", r"\bwhat day\b", r"\bcurrent date\b", r"\btoday's date\b",
            r"\boperating system\b", r"\bos info\b", r"\bwhat os\b", r"\bsystem info\b",
            r"\bcpu usage\b", r"\bprocessor usage\b", r"\bcpu load\b",
            r"\bhow much ram\b", r"\bram usage\b", r"\bhow much memory\b",
            r"\bmemory usage\b", r"\bram info\b", r"\bcurrent ram\b",
            r"\bdisk usage\b", r"\bdisk space\b", r"\bspace is left\b", r"\bhow much storage\b",
            r"\bbattery\b", r"\bpower status\b", r"\bcharging status\b",
            r"\bpython version\b", r"\bnetwork status\b", r"\bwifi status\b",
        ]

        # 3. Patterns for Hybrid / Reasoning about system state (needs Qwen + tools)
        self.hybrid_patterns = [
            r"\bexplain why (my )?(laptop|pc|computer|system) is slow\b",
            r"\bwhy is (my )?(laptop|pc|computer|system) (slow|lagging|freezing|crashing)\b",
            r"\bwhy is my (laptop|pc|computer|system)\b",
            r"\bhow can i free up (ram|disk|space)\b",
            r"\banalyze my (system|cpu|ram)\b",
        ]

        # 4. Patterns for Memory (personal, past interactions)
        self.memory_patterns = [
            r"\bwhat did i tell you\b", r"\bremember when\b", r"\bdo you remember\b",
            r"\bwe decided\b", r"\bi told you about\b", r"\bpast conversation\b"
        ]

        # 5. Patterns for Knowledge (factual lookups)
        self.knowledge_patterns = [
            r"\bwhat is (a |an )?\b", r"\bwhat are \b", r"\bexplain \b",
            r"\bdefine \b", r"\bhow does \b", r"\bwho is \b", r"\btell me about \b"
        ]

        self.identity_regex = re.compile("|".join(self.identity_patterns), re.IGNORECASE)
        self.tool_regex = re.compile("|".join(self.tool_patterns), re.IGNORECASE)
        self.hybrid_regex = re.compile("|".join(self.hybrid_patterns), re.IGNORECASE)
        self.memory_regex = re.compile("|".join(self.memory_patterns), re.IGNORECASE)
        self.knowledge_regex = re.compile("|".join(self.knowledge_patterns), re.IGNORECASE)

    def route(self, query: str) -> Route:
        """Determine the most appropriate context route for a user query."""
        q = query.strip()

        # 1. Identity takes top precedence for user facts
        if self.identity_regex.search(q):
            return Route.USER_IDENTITY

        # 2. Hybrid reasoning queries (Qwen + tools)
        if self.hybrid_regex.search(q):
            return Route.HYBRID

        # 3. Realtime Tools (direct system / environmental queries)
        if self.tool_regex.search(q):
            # Exceptions where "what is ..." is a factual concept question
            if re.search(r"\bwhat is (a |an )?(ram|cpu|operating system|python|disk|battery|network)\b", q, re.IGNORECASE):
                return Route.KNOWLEDGE
            return Route.REALTIME_TOOL

        # 4. User Memory
        if self.memory_regex.search(q):
            return Route.USER_MEMORY

        # 5. General Knowledge
        if self.knowledge_regex.search(q):
            return Route.KNOWLEDGE

        # Default
        return Route.NONE

    def is_deterministic(self, query: str, route: Route) -> bool:
        """
        Returns True if the request can be answered deterministically without invoking Qwen.
        """
        if route in (Route.USER_IDENTITY, Route.REALTIME_TOOL):
            return True
        return False

    def determine_tool(self, query: str) -> str:
        """If Route is REALTIME_TOOL or HYBRID, map to the specific tool name."""
        q = query.lower()
        if "time" in q: return "get_current_time"
        if "date" in q or "day" in q: return "get_current_date"
        if "battery" in q or "power" in q or "charging" in q: return "get_battery_status"
        if "ram" in q or "memory" in q: return "get_memory_usage"
        if "cpu" in q or "processor" in q: return "get_cpu_usage"
        if "disk" in q or "space" in q or "storage" in q: return "get_disk_usage"
        if "network" in q or "wifi" in q or "internet" in q or "ethernet" in q: return "get_network_status"
        if "python" in q: return "get_python_version"
        if "os" in q or "operating system" in q: return "get_os_info"

        return "get_system_info"

"""
Prompt Manager Module

Responsibility: Formatting and assembling raw context into structured prompts for the LLM.
"""

class PromptManager:
    """Builds structured prompts from templates and context."""

    def __init__(self, system_instruction: str = "You are Nomad, a helpful and concise local AI companion."):
        self.system_instruction = system_instruction

    def get_static_prefix(self) -> str:
        """
        Return the byte-identical static system-prompt prefix (Nomad persona + immutable contract)
        used for llama.cpp KV-cache prefix reuse across turns.
        """
        contract = (
            "Identity: Your name is Nomad. Maintain a warm, curious, grounded companion personality at all times.\n"
            "You are an offline-first AI companion. Follow this strict information contract:\n"
            "- MEMORY: Information from previous interactions.\n"
            "- TOOLS: Current real-world/system information.\n"
            "- MODEL KNOWLEDGE: Your own pretrained knowledge.\n"
            "- UNKNOWN: If you lack sufficient context or factual knowledge, DO NOT fabricate facts. Prefer honesty naturally (e.g., 'I don't know that yet', 'I'm not sure about that', 'I didn't quite catch what you meant').\n"
            "- NEVER claim a tool was used unless the tool result is explicitly provided below.\n"
            "- NEVER claim a memory exists if the memory section is empty.\n"
            "- NEVER fabricate current system values (time, date, CPU, RAM).\n"
        )
        return f"{self.system_instruction}\n\n{contract}"

    def build_system_prompt(self, context_data: dict) -> str:
        """
        Construct the system prompt with a strictly static prefix first for KV-cache reuse,
        appending all dynamic per-turn context (memories, tools, mood) at the end.
        """
        prompt = self.get_static_prefix()

        if context_data and "memories" in context_data:
            mems = context_data["memories"]
            if mems:
                prompt += "\n\n[USER MEMORY]\n"
                for m in mems:
                    mem_dict = None
                    if hasattr(m, 'memory') and isinstance(m.memory, dict):
                        mem_dict = m.memory
                    elif isinstance(m, dict):
                        mem_dict = m

                    if mem_dict:
                        if 'fact_value' in mem_dict:
                            content = f"{mem_dict.get('fact_key', '')}: {mem_dict['fact_value']}"
                        else:
                            content = mem_dict.get('fact', mem_dict.get('content', str(mem_dict)))
                    else:
                        content = getattr(m, 'content', getattr(m, 'fact', str(m)))
                    prompt += f"- {content}\n"

        if context_data and "tool_result" in context_data:
            tool = context_data["tool_result"]
            prompt += f"\n\n[REALTIME TOOL RESULT: {tool['name']}]\n"
            prompt += f"{tool['output']}\n"

        # Inject Mood context at the bottom to maximize stable prefix length for llama.cpp KV-cache reuse
        if context_data and "mood" in context_data:
            mood_state = context_data["mood"]
            if mood_state and mood_state.intensity > 0.0 and mood_state.mood.value != "NEUTRAL":
                instr = self._get_mood_instruction(mood_state)
                if instr:
                    prompt += f"\n\n{instr}"

        return prompt

    def _get_mood_instruction(self, state) -> str:
        """Translate structured mood into a compact behavioral instruction."""
        instructions = {
            "CALM": "Respond with a calming, grounded tone.",
            "CONTENT": "Respond with a relaxed, easygoing tone.",
            "CURIOUS": "Adopt an exploratory and inquisitive conversational delivery.",
            "AMUSED": "Respond with light, subtle amusement.",
            "HAPPY": "Respond with a subtly warm and positive tone.",
            "EXCITED": "Use noticeably energetic and enthusiastic delivery while remaining natural.",
            "PLAYFUL": "Allow light humor and playful phrasing where appropriate.",
            "SHY": "Respond with gentle, slightly understated warmth.",
            "FLUSTERED": "Sound momentarily caught off guard with natural composure.",
            "CONFIDENT": "Respond with clear, assured delivery.",
            "FOCUSED": "Prioritize clarity and direct problem-solving.",
            "CONCERNED": "Use attentive, careful, and supportive delivery.",
            "SAD": "Use a quieter, gentler, and more reflective delivery.",
            "DISAPPOINTED": "Adopt a mildly deflated, quiet tone.",
            "SURPRISED": "Express mild unexpected realization or surprise.",
            "NOSTALGIC": "Adopt a reflective, slightly wistful tone.",
            "FRUSTRATED": "Adopt a sharper, direct delivery, focused on resolving the problem.",
            "ANGRY": "Use a forceful, blunt, and intense delivery (while remaining controlled).",
            "IRRITATED": "Use shorter, direct phrasing. Reduce playfulness.",
            "RESENTFUL": "Adopt a colder, more distant and subdued delivery.",
            "DARK": "Adopt a dry, ominous, slightly unsettling delivery, allowing dark humor where appropriate.",
            "MENACING": "Adopt a serious, intimidating, and deliberate fictional tone."
        }
        instr = instructions.get(state.mood.value)
        if instr:
            if state.intensity < 0.3:
                return f"[Subtle Tone Modifier: {state.mood.value}]\n(Slightly influence your tone: {instr})"
            else:
                return f"[Tone Modifier: {state.mood.value} (Intensity: {state.intensity:.2f})]\n(Guidance only - maintain your core identity and do not exaggerate: {instr})"
        return ""

    def build_user_prompt(self, user_input: str) -> str:
        """Construct the user prompt."""
        return user_input

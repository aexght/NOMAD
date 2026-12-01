"""
Launcher Module

Responsibility: Bootstrapping the application — loading configuration,
wiring all modules together, and providing the canonical production-ready
Nomad conversation stack.

Dependency flow (personality → PromptManager → ConversationService):

    personalities/nomad.json
            ↓
    PersonalityLoader
            ↓
    PromptManager(system_instruction)
            ↓
    ConversationService(llm, prompt_manager, config, extractor, memory_manager)
            ↓
    LLMInterface → Qwen3-4B

The LLM provider is completely unaware of personality.
Memory/identity remain structurally separate.
"""

import logging
from pathlib import Path
from typing import Optional

from src.core.config import ConfigManager
from src.core.events import EventBus
from src.ai.personality import PersonalityLoader
from src.ai.prompt_manager import PromptManager
from src.ai.llm import LLMInterface
from src.ai.providers.llama_cpp import LlamaCppProvider
from src.ai.conversation import ConversationService
from src.memory.storage import StorageBackend
from src.memory.memory_manager import MemoryManager
from src.memory.extractor import MemoryExtractor

logger = logging.getLogger("nomad.Launcher")


class NomadStack:
    """
    Holds references to the live components of the Nomad runtime.
    Callers use this to interact with the system and shut it down cleanly.
    """
    def __init__(
        self,
        config: ConfigManager,
        llm: LLMInterface,
        extractor: MemoryExtractor,
        conversation: ConversationService,
        storage: StorageBackend,
        event_bus: EventBus,
        presence_manager = None,
        tts_provider = None,
        audio_player = None,
        stt_provider = None,
        microphone = None,
        voice_orchestrator = None,
        presence_surface = None,
        user_profile = None,
        speaker_verifier = None,
        personalizer = None,
        tool_manager = None,
        terminal_observer = None,
    ):
        self.config = config
        self.llm = llm
        self.extractor = extractor
        self.conversation = conversation
        self.storage = storage
        self.event_bus = event_bus
        self.presence_manager = presence_manager
        self.tts_provider = tts_provider
        self.audio_player = audio_player
        self.stt_provider = stt_provider
        self.microphone = microphone
        self.voice_orchestrator = voice_orchestrator
        self.presence_surface = presence_surface
        self.user_profile = user_profile
        self.speaker_verifier = speaker_verifier
        self.personalizer = personalizer
        self.tool_manager = tool_manager
        self.terminal_observer = terminal_observer

    def shutdown(self) -> None:
        """Cleanly shut down all components in strict dependency order (consumers first, storage/LLM last)."""
        logger.info("Shutting down Nomad stack.")
        if self.voice_orchestrator:
            try:
                self.voice_orchestrator.stop()
            except Exception as exc:
                logger.warning("Voice orchestrator stop raised: %s", exc)

        if self.conversation and hasattr(self.conversation, "shutdown"):
            try:
                self.conversation.shutdown()
            except Exception as exc:
                logger.warning("Conversation shutdown raised: %s", exc)

        if self.audio_player:
            try:
                self.audio_player.shutdown()
            except Exception as exc:
                logger.warning("Audio player shutdown raised: %s", exc)

        if self.presence_surface:
            try:
                self.presence_surface.stop()
            except Exception as exc:
                logger.warning("Presence surface stop raised: %s", exc)

        try:
            self.extractor.stop()
        except Exception as exc:
            logger.warning("Extractor stop raised: %s", exc)

        try:
            self.llm.shutdown()
        except Exception as exc:
            logger.warning("LLM shutdown raised: %s", exc)

        try:
            self.storage.shutdown()
        except Exception as exc:
            logger.warning("Storage shutdown raised: %s", exc)

        if self.terminal_observer:
            try:
                self.terminal_observer.shutdown()
            except Exception as exc:
                logger.warning("Terminal observer shutdown raised: %s", exc)
                
        logger.info("Nomad stack shut down.")


class Launcher:
    """
    Main entry point for starting Project Nomad.

    Usage (production):
        launcher = Launcher()
        stack = launcher.build_nomad_stack()
        stack.extractor.start()
        # hand stack.conversation to the UI layer

    Usage (tests):
        launcher = Launcher(config=test_config, db_path=test_db)
        stack = launcher.build_nomad_stack()
    """

    def __init__(
        self,
        config: Optional[ConfigManager] = None,
        db_path: Optional[str] = None,
    ):
        """
        Args:
            config: Pre-built ConfigManager. If None, loads from settings.json.
            db_path: Override database path (for tests). If None, uses config default.
        """
        if config is not None:
            self._config = config
        else:
            self._config = ConfigManager()
            self._config.load()

        self._db_path = db_path

    def build_nomad_stack(self) -> NomadStack:
        """
        Construct and wire the complete Nomad runtime stack.

        Personality is loaded here — once — and injected into PromptManager.
        No downstream component knows about personality files.
        """
        config = self._config

        # ── 1. Personality ────────────────────────────────────────────────────
        personality_name = config.get("personality.active", "nomad")
        loader = PersonalityLoader()
        personality = loader.load(personality_name)
        system_instruction = loader.build_system_instruction(personality)
        logger.info("Active personality: %s", personality.display_name)

        # ── 2. Prompt layer ───────────────────────────────────────────────────
        prompt_manager = PromptManager(system_instruction=system_instruction)

        # ── 3. Event bus ──────────────────────────────────────────────────────
        event_bus = EventBus()

        # ── 3.5 Presence ──────────────────────────────────────────────────────
        from src.core.presence import PresenceManager
        presence_manager = PresenceManager(config=config, event_bus=event_bus)

        # ── 4. Storage, memory & identity profile ─────────────────────────────
        db_path = self._db_path or "memory_data/nomad_memory.sqlite"
        storage = StorageBackend(db_path=db_path)
        storage.initialize_database()
        memory_manager = MemoryManager(storage, event_bus)

        from src.memory.profile import UserProfile
        user_profile = UserProfile(config=config)

        # ── 5. LLM ────────────────────────────────────────────────────────────
        from src.ai.llm import GenerationOptions
        model_path = config.get("ai.model", "models/Qwen3-4B-Q4_K_M.gguf")
        default_llm_opts = GenerationOptions(
            temperature=float(config.get("ai.temperature", 0.7)),
            max_tokens=int(config.get("ai.max_tokens", 1024)),
            context_size=int(config.get("ai.context_size", 4096)),
            timeout_seconds=float(config.get("ai.timeout_seconds", 180.0)),
            threads=int(config.get("ai.threads", 4)),
            gpu_layers=int(config.get("ai.gpu_layers", 0)),
            extra={
                "n_batch": int(config.get("ai.n_batch", 512)),
                "n_threads_batch": int(config.get("ai.threads", 4)),
                "bypass_thinking": True,
            },
        )
        provider = LlamaCppProvider(model_path=model_path, options=default_llm_opts)
        llm = LLMInterface(provider)

        # ── 6. Extractor ──────────────────────────────────────────────────────
        extractor = MemoryExtractor(llm, memory_manager, event_bus)

        # ── 6.5 Mood ──────────────────────────────────────────────────────────
        from src.mood.mood_engine import MoodEngine
        mood_enabled = config.get("mood.enabled", True)
        mood_engine = MoodEngine(config=config, event_bus=event_bus) if mood_enabled else None

        # ── 6.7 Speech ────────────────────────────────────────────────────────
        speech_enabled = config.get("speech.tts.enabled", False)
        tts_provider = None
        audio_player = None
        voice_adapter = None
        if speech_enabled:
            from src.speech.tts import KokoroProvider, VoiceAdapter
            from src.speech.audio_player import SounddevicePlayer
            tts_provider = KokoroProvider()
            voice_adapter = VoiceAdapter()
            audio_player = SounddevicePlayer(event_bus=event_bus)
            logger.info("Speech (TTS) initialized.")

        # ── 6.8 Speech-to-Text (STT) ──────────────────────────────────────────
        stt_enabled = config.get("speech.stt.enabled", False)
        stt_provider = None
        microphone = None
        if stt_enabled:
            from src.speech.stt import FasterWhisperProvider
            from src.speech.microphone import MicrophoneManager
            
            model_size = config.get("speech.stt.model", "base")
            init_prompt = config.get("speech.stt.initial_prompt", None)
            stt_provider = FasterWhisperProvider(model_size=model_size, initial_prompt=init_prompt)
            microphone = MicrophoneManager()
            logger.info("Speech-To-Text (STT) and Microphone initialized.")

        # ── 6.9 Tools ─────────────────────────────────────────────────────────
        from src.tools.tool_manager import ToolManager
        tool_manager = ToolManager(config=config)

        # ── 7. Conversation ───────────────────────────────────────────────────
        conversation = ConversationService(
            llm=llm,
            prompt_manager=prompt_manager,
            config=config,
            extractor=extractor,
            memory_manager=memory_manager,
            mood_engine=mood_engine,
            tts_provider=tts_provider,
            audio_player=audio_player,
            voice_adapter=voice_adapter,
            presence_manager=presence_manager,
            event_bus=event_bus
        )
        
        conversation.set_tool_manager(tool_manager)
        conversation.set_user_profile(user_profile)

        # ── 8. Voice Orchestrator ─────────────────────────────────────────────
        voice_orchestrator = None
        speaker_verifier = None
        personalizer = None
        voice_mode_enabled = config.get("speech.voice_mode.enabled", False)
        if voice_mode_enabled and stt_provider and microphone:
            from src.speech.speaker_verification import SpeakerVerifier
            from src.speech.personalization import SpeechPersonalizer
            from src.speech.orchestrator import VoiceOrchestrator
            speaker_verifier = SpeakerVerifier(config=config)
            personalizer = SpeechPersonalizer(config=config, user_profile=user_profile)
            voice_orchestrator = VoiceOrchestrator(
                microphone=microphone,
                stt_provider=stt_provider,
                conversation=conversation,
                config=config,
                presence_manager=presence_manager,
                speaker_verifier=speaker_verifier,
                personalizer=personalizer,
                event_bus=event_bus
            )
            logger.info("Voice Orchestrator initialized with Speaker Verification and Personalization.")

        # ── 9. Shape Controller (desktop presence dot) ─────────────────────────
        presence_surface = None
        if config.get("ui.enabled", True):
            from src.ui.shape.controller import ShapeController
            presence_surface = ShapeController(
                config=config,
                presence_manager=presence_manager,
                event_bus=event_bus
            )

        # ── 9.5 Terminal Observer (observability stream) ───────────────────────
        from src.ui.terminal_observer import TerminalObserver
        terminal_observer = TerminalObserver(event_bus=event_bus, config=config)

        return NomadStack(
            config=config,
            llm=llm,
            extractor=extractor,
            conversation=conversation,
            storage=storage,
            event_bus=event_bus,
            presence_manager=presence_manager,
            tts_provider=tts_provider,
            audio_player=audio_player,
            stt_provider=stt_provider,
            microphone=microphone,
            voice_orchestrator=voice_orchestrator,
            presence_surface=presence_surface,
            user_profile=user_profile,
            speaker_verifier=speaker_verifier,
            personalizer=personalizer,
            tool_manager=tool_manager,
            terminal_observer=terminal_observer,
        )

    def start(self) -> NomadStack:
        """Build the stack, start the UI and extractor worker, and return the running stack."""
        from src.core.events import Event
        stack = self.build_nomad_stack()
        stack.event_bus.publish(Event(event_name="SYSTEM_STATE", source="Launcher", payload={"state": "STARTING"}))
        
        # Warm up models in background to prevent first-wake latency
        if stack.tts_provider and stack.voice_orchestrator:
            import threading
            def _warm_background():
                try:
                    # Warm up Qwen if voice mode is enabled (for fast first-response)
                    voice_mode_enabled = stack.config.get("speech.voice_mode.enabled", False)
                    if voice_mode_enabled:
                        if stack.llm and hasattr(stack.llm.provider, '_get_or_load'):
                            logger.info("Warming up Qwen LLM...")
                            stack.event_bus.publish(Event(event_name="SYSTEM_STATE", source="Launcher", payload={"state": "LOADING_MODEL", "model": "Qwen3-4B"}))
                            stack.llm.provider._get_or_load(stack.llm.provider._default_options)
                            # Prefill static system prompt into KV cache to eliminate first-turn prefill latency
                            if stack.conversation and hasattr(stack.conversation, "_prompt_manager"):
                                try:
                                    warm_sys = stack.conversation._prompt_manager.build_system_prompt({})
                                    from src.ai.llm import GenerationOptions
                                    warm_opts = GenerationOptions(
                                        max_tokens=1,
                                        context_size=int(stack.config.get("ai.context_size", 4096)),
                                        threads=int(stack.config.get("ai.threads", 4)),
                                        gpu_layers=int(stack.config.get("ai.gpu_layers", 0)),
                                        extra={"bypass_thinking": True, "n_batch": int(stack.config.get("ai.n_batch", 512))},
                                    )
                                    stack.llm.generate("warmup", system_prompt=warm_sys, options=warm_opts)
                                except Exception as warm_err:
                                    logger.debug(f"KV-cache warm prefill bypassed: {warm_err}")
                            logger.info("Qwen LLM warm-up complete.")
                        
                        if stack.stt_provider and hasattr(stack.stt_provider, '_ensure_loaded'):
                            logger.info("Warming up Faster-Whisper STT...")
                            stack.event_bus.publish(Event(event_name="SYSTEM_STATE", source="Launcher", payload={"state": "LOADING_MODEL", "model": "Faster-Whisper"}))
                            stack.stt_provider._ensure_loaded()
                            logger.info("Faster-Whisper STT warm-up complete.")
                
                    logger.info("Warming up Kokoro TTS model...")
                    stack.event_bus.publish(Event(event_name="SYSTEM_STATE", source="Launcher", payload={"state": "LOADING_MODEL", "model": "Kokoro TTS"}))
                    from src.mood.emotional_state import Mood
                    from src.speech.tts import VoiceProfile
                    v_state = stack.conversation._voice_adapter.get_voice_state(Mood.NEUTRAL, 0.5)
                    v_profile = VoiceProfile.from_config(stack.config)
                    # A tiny valid pronounceable phrase to initialize phonemizer/model
                    # The generated audio is simply discarded here.
                    stack.tts_provider.synthesize("Ready.", v_state, v_profile)
                    logger.info("Kokoro TTS warm-up complete.")
                    
                    logger.info("Nomad is ready.")
                    stack.event_bus.publish(Event(event_name="SYSTEM_STATE", source="Launcher", payload={"state": "READY"}))
                    if stack.voice_orchestrator:
                        logger.info("Activating Voice Orchestrator live audio streams...")
                        stack.voice_orchestrator.start()
                except Exception as e:
                    logger.error(f"Warm-up failed: {e}")
                    stack.event_bus.publish(Event(event_name="SYSTEM_STATE", source="Launcher", payload={"state": "ERROR", "reason": f"Startup failure: {e}"}))
                    if stack.voice_orchestrator:
                        stack.voice_orchestrator.start()

            threading.Thread(target=_warm_background, daemon=True).start()
        else:
            logger.info("Nomad is ready.")
            stack.event_bus.publish(Event(event_name="SYSTEM_STATE", source="Launcher", payload={"state": "READY"}))
            if stack.voice_orchestrator:
                stack.voice_orchestrator.start()
            
        if stack.presence_surface:
            stack.presence_surface.start()
        stack.extractor.start()
        return stack

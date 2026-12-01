import logging
import re
import uuid
import time
import queue
import threading
from typing import Optional, List, Dict, Generator


from src.ai.llm import LLMInterface, GenerationOptions
from src.ai.prompt_manager import PromptManager
from src.memory.extractor import MemoryExtractor
from src.core.config import ConfigManager

logger = logging.getLogger("nomad.Conversation")


class RepetitionDetector:
    """
    Detects pathological streaming generation loops (e.g. repeated lines/sentences).
    Preserves legitimate poetic repetition (e.g. 2-line refrains like Robert Frost's
    'And miles to go before I sleep / And miles to go before I sleep').
    Triggers when 3 or more consecutive identical sentences/phrases occur,
    or when 4 identical non-trivial sentences occur within a sliding window of 8.
    """
    def __init__(self, max_consecutive: int = 3, window_size: int = 8, max_in_window: int = 4):
        self._max_consecutive = max_consecutive
        self._window_size = window_size
        self._max_in_window = max_in_window
        self._recent_sentences: List[str] = []
        self._consecutive_count: int = 1
        self._last_normalized: str = ""

    def _normalize(self, text: str) -> str:
        cleaned = re.sub(r'[^\w\s]', '', text.lower()).strip()
        return re.sub(r'\s+', ' ', cleaned)

    def check_sentence(self, sentence: str) -> tuple[bool, Optional[str]]:
        norm = self._normalize(sentence)
        words = norm.split()
        if len(words) < 3 and len(norm) < 12:
            return False, None

        if norm == self._last_normalized:
            self._consecutive_count += 1
            if self._consecutive_count >= self._max_consecutive:
                return True, norm
        else:
            self._consecutive_count = 1
            self._last_normalized = norm

        self._recent_sentences.append(norm)
        if len(self._recent_sentences) > self._window_size:
            self._recent_sentences.pop(0)

        if self._recent_sentences.count(norm) >= self._max_in_window:
            return True, norm

        return False, None

    def check_text_loop(self, text: str) -> tuple[bool, Optional[str]]:
        lines = [self._normalize(l) for l in text.split('\n') if l.strip()]
        consec = 1
        last_l = ""
        for l in lines:
            if len(l.split()) < 3 and len(l) < 12:
                continue
            if l == last_l:
                consec += 1
                if consec >= self._max_consecutive:
                    return True, l
            else:
                consec = 1
                last_l = l
        return False, None


class ConversationService:
    """
    Coordinates the text generation flow and delegates background memory extraction.
    """
    def __init__(
        self,
        llm: LLMInterface,
        prompt_manager: PromptManager,
        config: ConfigManager,
        extractor: Optional[MemoryExtractor] = None,
        memory_manager = None,
        mood_engine = None,
        tts_provider = None,
        audio_player = None,
        voice_adapter = None,
        presence_manager = None,
        event_bus = None
    ):
        self._llm = llm
        self._prompt_manager = prompt_manager
        self._config = config
        self._extractor = extractor
        self._memory_manager = memory_manager
        self._mood_engine = mood_engine
        self._tts_provider = tts_provider
        self._audio_player = audio_player
        self._voice_adapter = voice_adapter
        self._presence = presence_manager
        self._event_bus = event_bus or (getattr(presence_manager, '_event_bus', None) if presence_manager else None)
        self._history: List[Dict[str, str]] = []
        self._session_id = str(uuid.uuid4())

        # Bounded asynchronous sentence-synthesis pipeline
        self._tts_queue: queue.Queue = queue.Queue(maxsize=100)
        self._current_turn_id: int = 0
        self._tts_running: bool = True
        self._tts_busy: bool = False
        self._is_generating: bool = False
        self._tts_lock = threading.Lock()
        self._tts_worker_thread = threading.Thread(
            target=self._tts_worker_loop,
            daemon=True,
            name="NomadTTSWorker"
        )
        self._tts_worker_thread.start()

        # New context layers
        from src.ai.context_router import ContextRouter
        from src.ai.greeting import GreetingIntentDetector
        self._router = ContextRouter()
        self._greeting_detector = GreetingIntentDetector()
        self._tool_manager = None
        self._user_profile = None
        self.last_turn_metrics: Dict[str, float] = {}

    def _tts_worker_loop(self):
        """Dedicated background worker thread for serialized, pipelined Kokoro TTS synthesis."""
        while self._tts_running:
            try:
                item = self._tts_queue.get(timeout=0.1)
            except Exception:
                continue

            if item is None:
                self._tts_queue.task_done()
                break

            turn_id, sentence, v_state, v_profile = item

            # Discard if cancelled by barge-in or a newer conversational turn
            if turn_id != self._current_turn_id or not self._tts_running:
                self._tts_queue.task_done()
                continue

            self._tts_busy = True
            try:
                t0 = time.time()
                audio_data, sample_rate = self._tts_provider.synthesize(sentence, v_state, v_profile)
                synth_ms = (time.time() - t0) * 1000
                logger.info(
                    f"[TTS_DISPATCH turn_id={turn_id}] state={v_state.emotional_delivery} "
                    f"base_spd={v_profile.base_speed:.2f} style_mult={v_state.speed:.2f} "
                    f"eff_spd={v_profile.base_speed * v_state.speed:.4f} "
                    f"sent_pause={v_state.sentence_pause:.2f}s clause_pause={v_state.clause_pause:.2f}s "
                    f"voice={v_state.voice_override or v_profile.voice_id} ({synth_ms:.1f}ms)"
                )

                # Verify turn was not cancelled while synthesis was running
                if turn_id == self._current_turn_id and self._tts_running and self._audio_player:
                    self._audio_player.enqueue(audio_data, sample_rate)
            except Exception as e:
                logger.error(f"Pipelined TTS synthesis failed for sentence: {e}")
            finally:
                self._tts_busy = False
                self._tts_queue.task_done()

    def _queue_sentence_synthesis(self, sentence: str, context_data: dict, turn_id: int) -> bool:
        """Enqueue a completed sentence for background synthesis. Returns True if queued."""
        speech_enabled = self._config.get("speech.tts.enabled", False)
        if not speech_enabled or not self._tts_provider or not self._voice_adapter or not self._audio_player:
            return False
        sentence = sentence.strip()
        # Filter out non-alphanumeric tiny fragments to prevent phonemizer issues
        if not sentence or not any(c.isalnum() for c in sentence):
            return False
        try:
            mood_obj = context_data.get("mood")
            if not mood_obj:
                from src.mood.emotional_state import EmotionalState, Mood
                mood_obj = EmotionalState(mood=Mood.NEUTRAL, intensity=0.0)

            v_state = self._voice_adapter.get_voice_state(mood_obj.mood, mood_obj.intensity)
            from src.speech.tts import VoiceProfile
            v_profile = VoiceProfile.from_config(self._config)
            # Robust retry loop: do not drop sentences during active response generation
            while self._tts_running and turn_id == self._current_turn_id:
                try:
                    self._tts_queue.put((turn_id, sentence, v_state, v_profile), timeout=0.2)
                    return True
                except queue.Full:
                    continue
        except Exception as e:
            logger.error(f"Failed to queue sentence for TTS synthesis: {e}")
        return False

    def stop_speech(self):
        """Immediately cancel pending synthesis and stop audio playback."""
        with self._tts_lock:
            self._current_turn_id += 1
            while not self._tts_queue.empty():
                try:
                    self._tts_queue.get_nowait()
                    self._tts_queue.task_done()
                except Exception:
                    break
        if self._audio_player:
            self._audio_player.stop()

    def is_speaking(self) -> bool:
        """Return True if TTS is actively synthesizing or audio playback is active/queued."""
        if self._tts_busy or not self._tts_queue.empty():
            return True
        if self._audio_player:
            is_playing = getattr(self._audio_player, "_is_playing", False)
            q = getattr(self._audio_player, "_queue", None)
            q_has_data = (q is not None and not q.empty())
            buf = getattr(self._audio_player, "_buffer", None)
            buf_has_data = (buf is not None and len(buf) > 0)
            return is_playing or q_has_data or buf_has_data
        return False

    @staticmethod
    def _find_sentence_boundary(
        buffer: str,
        is_final: bool = False,
        first_chunk: bool = False,
    ) -> Optional[int]:
        """
        Finds the boundary index of the first complete sentence in buffer.
        Avoids cutting inside decimals (e.g. 3.15), abbreviations (e.g., Dr., Mr., etc.),
        or dialogue quotes followed by lowercase attribution clauses ("Wait!" she whispered).
        When first_chunk=True, allows early flushing on a strong clause boundary (,, ;, :, —,  - )
        once buffered text is >= 36 chars AND >= 6 words.
        """
        abbrevs = {
            "mr.", "mrs.", "ms.", "dr.", "prof.", "sr.", "jr.",
            "vs.", "etc.", "e.g.", "i.e.", "approx.", "dept.", "est.", "fig.",
            "st.", "ave.", "rd.", "blvd.", "co.", "corp.", "inc."
        }
        para_match = re.search(r'\n{2,}', buffer)
        para_idx = para_match.end() if para_match else None

        pattern = re.compile(r'([.!?]+[\'"”’\)]*)(\s+|\n+)')
        best_idx = None

        for match in pattern.finditer(buffer):
            punct = match.group(1)
            start_punct = match.start(1)
            end_idx = match.end()

            # Never split inside numbers/decimals like 3.15
            if '.' in punct and start_punct > 0 and buffer[start_punct - 1].isdigit():
                after_ws = buffer[end_idx:]
                if after_ws and after_ws[0].isdigit():
                    continue

            # Abbreviation check: if punctuation contains '.', check preceding word
            if '.' in punct:
                pre = buffer[:start_punct].rstrip()
                word_match = re.search(r'[a-zA-Z0-9\.\-]+$', pre)
                if word_match:
                    token = (word_match.group(0) + '.').lower()
                    if token in abbrevs or re.match(r'^[a-z]\.$', token):
                        continue

            # Check next non-whitespace character
            after_ws = buffer[end_idx:]
            if after_ws:
                next_char = after_ws[0]
                # A period followed by lowercase is not a sentence boundary
                if '.' in punct and next_char.islower():
                    continue
                # Attribution check on quotes: e.g. "Wait!" she said
                if any(q in punct for q in ['"', "'", '”', '’']) and next_char.islower():
                    continue
            elif not is_final:
                continue

            best_idx = end_idx
            break

        if best_idx is None:
            nl_match = re.search(r'\n+', buffer)
            if nl_match:
                best_idx = nl_match.end()
        elif para_idx is not None and para_idx < best_idx:
            best_idx = para_idx

        if first_chunk:
            clause_pattern = re.compile(r'([,;:]\s+|\s+-\s+|—\s*)')
            for cmatch in clause_pattern.finditer(buffer):
                c_start = cmatch.start(1)
                c_end = cmatch.end()

                # If an earlier or equal sentence boundary exists, prefer the full sentence boundary
                if best_idx is not None and c_end >= best_idx:
                    break

                delim = cmatch.group(1)
                after_clause = buffer[c_end:]
                if delim.startswith("—") and not delim.endswith((" ", "\t", "\n")) and not after_clause and not is_final:
                    continue

                # Avoid splitting inside numbers/decimals or timestamps
                if c_start > 0 and buffer[c_start - 1].isdigit() and after_clause and after_clause[0].isdigit():
                    continue

                # Avoid splitting directly after abbreviations like "e.g.," or "Dr.,"
                pre_clause = buffer[:c_start].rstrip()
                abbr_match = re.search(r'[a-zA-Z0-9\.\-]+$', pre_clause)
                if abbr_match and abbr_match.group(0).lower() in abbrevs:
                    continue

                candidate = buffer[:c_end].strip()
                if len(candidate) >= 36 and len(candidate.split()) >= 6:
                    return c_end

        return best_idx

    @classmethod
    def _split_into_sentences(cls, text: str) -> List[str]:
        """Splits text into sentences using robust boundary detection."""
        sentences = []
        buf = text
        while buf:
            idx = cls._find_sentence_boundary(buf, is_final=True)
            if idx is not None and idx > 0:
                sent = buf[:idx].strip()
                if sent:
                    sentences.append(sent)
                buf = buf[idx:]
            else:
                if buf.strip():
                    sentences.append(buf.strip())
                break
        return sentences

    def is_delivering_response(self) -> bool:
        """Return True if LLM is generating, TTS is synthesizing/queued, or audio is playing/buffered."""
        if getattr(self, "_is_generating", False):
            return True
        return self.is_speaking()

    def wait_for_speech_completion(self, timeout: float = 30.0) -> bool:
        """Block until all queued TTS synthesis and audio playback finishes, or timeout occurs."""
        t0 = time.time()
        while time.time() - t0 < timeout:
            if not self.is_speaking():
                return True
            time.sleep(0.05)
        return False

    def shutdown(self):
        """Cleanly shut down the conversation service and background synthesis worker."""
        self._tts_running = False
        self.stop_speech()
        try:
            self._tts_queue.put_nowait(None)
        except Exception:
            pass
        if self._tts_worker_thread and self._tts_worker_thread.is_alive():
            self._tts_worker_thread.join(timeout=2.0)

    def set_tool_manager(self, tm):
        self._tool_manager = tm

    def set_user_profile(self, up):
        self._user_profile = up

    @property
    def history(self):
        return self._history

    def generate_reply(self, user_text: str, stream: bool = True) -> Generator[str, None, str]:
        """
        Processes a user message, generates a reply (streaming),
        and queues background extraction if enabled.
        """
        self._is_generating = True
        try:
            full_reply = yield from self._generate_reply_internal(user_text, stream=stream)
            return full_reply
        finally:
            self._is_generating = False

    def _generate_reply_internal(self, user_text: str, stream: bool = True) -> Generator[str, None, str]:
        t_turn_start = time.perf_counter()
        tts_first_chunk_ms: Optional[float] = None

        # 1. Update history
        self._history.append({"role": "user", "content": user_text})
        
        if self._presence:
            self._presence.mark_activity()
            from src.core.presence import PresenceState
            self._presence.set_state(PresenceState.THINKING, reason="Generating reply")
        
        voice_mode = self._config.get("speech.voice_mode.enabled", False)
        if self._event_bus and not voice_mode:
            from src.core.events import Event
            self._event_bus.publish(Event(event_name="USER_SPOKE", source="Conversation", payload={"text": user_text}))
        
        context_data = {}
        # 1.5 Update mood
        if self._mood_engine:
            self._mood_engine.process_interaction(user_text)
            context_data["mood"] = self._mood_engine.state
            
        speech_enabled = self._config.get("speech.tts.enabled", False)

        # Stop prior speech and establish a new unique turn ID for this interaction
        with self._tts_lock:
            self._current_turn_id += 1
            active_turn_id = self._current_turn_id
            while not self._tts_queue.empty():
                try:
                    self._tts_queue.get_nowait()
                    self._tts_queue.task_done()
                except Exception:
                    break
        if speech_enabled and self._audio_player:
            self._audio_player.stop()

        # FAST ROUTING: Greetings
        intent, has_extra = self._greeting_detector.detect_greeting(user_text)
        if intent and not has_extra:
            reply, _ = self._greeting_detector.get_response(intent)

            if self._queue_sentence_synthesis(reply, context_data, active_turn_id):
                tts_first_chunk_ms = (time.perf_counter() - t_turn_start) * 1000.0
            self._history.append({"role": "assistant", "content": reply})
            total_turn_ms = (time.perf_counter() - t_turn_start) * 1000.0
            self.last_turn_metrics = {
                "turn_id": active_turn_id,
                "route": "FAST_GREETING",
                "llm_ttft_ms": 0.0,
                "tts_first_chunk_ms": round(tts_first_chunk_ms, 2) if tts_first_chunk_ms is not None else 0.0,
                "total_turn_ms": round(total_turn_ms, 2),
            }
            if self._presence and not speech_enabled:
                from src.core.presence import PresenceState
                self._presence.set_state(PresenceState.IDLE, reason="Fast reply complete")
            yield reply
            return reply

        # 2. Context Routing & Retrieval
        t0 = time.time()
        fast_reply = None

        from src.ai.context_router import Route
        route = self._router.route(user_text)
        logger.info(f"Context Route: {route.name}")
        
        if route == Route.USER_IDENTITY and self._user_profile:
            try:
                answer = self._user_profile.answer_identity_query(user_text)
                if answer:
                    fast_reply = answer
                    logger.info(f"Identity query answered deterministically: '{fast_reply}'")
            except Exception as e:
                logger.error(f"Identity retrieval failed: {e}")

        elif route == Route.USER_MEMORY and self._memory_manager:
            try:
                results = self._memory_manager.retrieve(user_text, limit=3)
                if results:
                    context_data["memories"] = results
                    logger.info(f"Retrieved {len(results)} memories in {time.time()-t0:.3f}s.")
            except Exception as e:
                logger.error(f"Memory retrieval failed: {e}")
                
        elif route in (Route.REALTIME_TOOL, Route.HYBRID) and self._tool_manager:
            tool_name = self._router.determine_tool(user_text)
            try:
                result = self._tool_manager.execute(tool_name)
                if result:
                    context_data["tool_result"] = {"name": tool_name, "output": result}
                    logger.info(f"Executed tool {tool_name} in {time.time()-t0:.3f}s: '{result}'")
                    if route == Route.REALTIME_TOOL:
                        if tool_name == "get_current_time":
                            fast_reply = f"The current time is {result}."
                        elif tool_name == "get_current_date":
                            fast_reply = f"Today is {result}."
                        else:
                            fast_reply = result
            except Exception as e:
                logger.error(f"Tool execution failed: {e}")
                if route == Route.REALTIME_TOOL:
                    fast_reply = "Nomad doesn't have access to that right now."

        if fast_reply:
            if self._event_bus:
                from src.core.events import Event
                self._event_bus.publish(Event(event_name="NOMAD_REPLY", source="Conversation", payload={"text": fast_reply}))
            if self._queue_sentence_synthesis(fast_reply, context_data, active_turn_id):
                tts_first_chunk_ms = (time.perf_counter() - t_turn_start) * 1000.0
            self._history.append({"role": "assistant", "content": fast_reply})
            total_turn_ms = (time.perf_counter() - t_turn_start) * 1000.0
            self.last_turn_metrics = {
                "turn_id": active_turn_id,
                "route": route.name,
                "llm_ttft_ms": 0.0,
                "tts_first_chunk_ms": round(tts_first_chunk_ms, 2) if tts_first_chunk_ms is not None else 0.0,
                "total_turn_ms": round(total_turn_ms, 2),
            }
            if self._presence and not speech_enabled:
                from src.core.presence import PresenceState
                self._presence.set_state(PresenceState.IDLE, reason="Fast tool reply complete")
            # Defer extraction queue logic to the end of fast path
            extraction_enabled = self._config.get("memory.extraction.enabled", False)
            voice_mode = self._config.get("speech.voice_mode.enabled", False)
            if extraction_enabled and self._extractor and not voice_mode:
                self._extractor.submit(self._history.copy(), self._session_id)
            yield fast_reply
            return fast_reply

        # 3. Build prompt
        t_prompt_start = time.perf_counter()
        sys_prompt = self._prompt_manager.build_system_prompt(context_data)
        prompt_prep_ms = (time.perf_counter() - t_prompt_start) * 1000.0
        
        # BOUNDED HOT CONTEXT WITH TOKEN-BUDGET PROTECTION
        MAX_CONTEXT_TURNS = 6  # 3 pairs of user/assistant
        raw_history = self._history[-MAX_CONTEXT_TURNS:]
        hot_history = []
        for msg in raw_history:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            # Budget protection: Cap historical assistant turns to prevent unbounded prompt prefill latency on CPU
            if role == "assistant" and len(content.split()) > 150:
                truncated_content = " ".join(content.split()[:150]) + "..."
                hot_history.append({"role": role, "content": truncated_content})
            else:
                hot_history.append({"role": role, "content": content})
        
        # Request-aware token budgeting:
        # Full token budget (1024) for explicit creative requests, poetry, storytelling, or deep explanations;
        # Balanced budget (220) for everyday check-ins and casual conversation to prevent runaway monologues on CPU.
        import re
        is_creative_or_long = bool(re.search(
            r"\b(poem|poetry|story|narrate|tale|essay|explain in detail|detailed|step by step|write a|code|script|lyrics)\b",
            user_text,
            re.IGNORECASE
        ))
        if is_creative_or_long or not speech_enabled:
            max_tokens = self._config.get("ai.max_tokens", 1024)
        else:
            max_tokens = self._config.get("ai.casual_max_tokens", 220)
            
        opts = GenerationOptions(
            temperature=self._config.get("ai.temperature", 0.6),
            max_tokens=max_tokens,
            context_size=self._config.get("ai.context_size", 4096),
            threads=self._config.get("ai.threads", 4),
        )
        
        opts.extra["messages"] = hot_history
        opts.extra["repeat_penalty"] = float(self._config.get("ai.repeat_penalty", 1.15))
        opts.extra["n_batch"] = int(self._config.get("ai.n_batch", 512))
        opts.extra["n_threads_batch"] = int(self._config.get("ai.threads", 4))
        
        # 3. Generate response
        full_reply = ""
        rep_detector = RepetitionDetector()
        loop_detected = False
        loop_pattern = None

        t_gen_start = time.perf_counter()
        first_chunk_ttft_ms = None
        token_count = 0

        if stream:
            sentence_buffer = ""
            is_first_spoken_chunk = True
            for chunk in self._llm.generate_stream(user_text, system_prompt=sys_prompt, options=opts):
                if first_chunk_ttft_ms is None:
                    first_chunk_ttft_ms = (time.perf_counter() - t_gen_start) * 1000.0
                token_count += 1
                # Break if barge-in occurred
                if self._presence:
                    from src.core.presence import PresenceState
                    if self._presence.state not in (PresenceState.THINKING, PresenceState.SPEAKING):
                        logger.info("LLM generation aborted due to state change.")
                        self.stop_speech()
                        break
                full_reply += chunk
                sentence_buffer += chunk

                # Check for line-level repetition in output stream
                is_line_loop, pattern = rep_detector.check_text_loop(full_reply)
                if is_line_loop:
                    loop_detected = True
                    loop_pattern = pattern
                    logger.warning(f"Pathological repetition loop detected on line: '{pattern}'. Halting generation.")
                    self.stop_speech()
                    break
                
                if self._event_bus:
                    from src.core.events import Event
                    self._event_bus.publish(Event(event_name="NOMAD_CHUNK", source="Conversation", payload={"chunk": chunk}))

                # Sentence & first-chunk clause boundary detection
                while True:
                    boundary_idx = self._find_sentence_boundary(
                        sentence_buffer,
                        is_final=False,
                        first_chunk=is_first_spoken_chunk,
                    )
                    if boundary_idx is not None and boundary_idx > 0:
                        sentence = sentence_buffer[:boundary_idx]
                        sentence_buffer = sentence_buffer[boundary_idx:]

                        is_sent_loop, s_pattern = rep_detector.check_sentence(sentence)
                        if is_sent_loop:
                            loop_detected = True
                            loop_pattern = s_pattern
                            logger.warning(f"Pathological sentence loop detected: '{s_pattern}'. Halting generation.")
                            self.stop_speech()
                            break

                        queued = self._queue_sentence_synthesis(sentence, context_data, active_turn_id)
                        if queued and tts_first_chunk_ms is None:
                            tts_first_chunk_ms = (time.perf_counter() - t_turn_start) * 1000.0
                        if any(c.isalnum() for c in sentence):
                            is_first_spoken_chunk = False
                    else:
                        break

                if loop_detected:
                    break
                        
                yield chunk
            
            # Synthesize any remaining text if no loop occurred
            if not loop_detected and sentence_buffer.strip():
                queued = self._queue_sentence_synthesis(sentence_buffer, context_data, active_turn_id)
                if queued and tts_first_chunk_ms is None:
                    tts_first_chunk_ms = (time.perf_counter() - t_turn_start) * 1000.0

            if loop_detected and loop_pattern:
                logger.info(f"Loop guard active: truncated runaway repetition for pattern '{loop_pattern}'.")
                # Prune trailing runaway repeating instances from full_reply
                lines = full_reply.split('\n')
                cleaned_lines = []
                seen_count = 0
                for line in lines:
                    norm = rep_detector._normalize(line)
                    if norm == loop_pattern:
                        seen_count += 1
                        if seen_count > 1:
                            continue
                    cleaned_lines.append(line)
                full_reply = "\n".join(cleaned_lines).rstrip()

            gen_duration_ms = (time.perf_counter() - t_gen_start) * 1000.0
            total_turn_ms = (time.perf_counter() - t_turn_start) * 1000.0
            ttft_val = first_chunk_ttft_ms if first_chunk_ttft_ms is not None else 0.0
            tts_fc_val = tts_first_chunk_ms if tts_first_chunk_ms is not None else 0.0
            self.last_turn_metrics = {
                "turn_id": active_turn_id,
                "route": route.name,
                "llm_ttft_ms": round(ttft_val, 2),
                "tts_first_chunk_ms": round(tts_fc_val, 2),
                "total_turn_ms": round(total_turn_ms, 2),
            }
            logger.info(
                f"[CONVERSATION_LATENCY_BREAKDOWN turn_id={active_turn_id}] "
                f"route={route.name} | "
                f"prompt_prep={prompt_prep_ms:.1f}ms | "
                f"ttft={ttft_val:.1f}ms | "
                f"tts_first_chunk={tts_fc_val:.1f}ms | "
                f"llm_gen={gen_duration_ms:.1f}ms | "
                f"total_turn={total_turn_ms:.1f}ms | "
                f"chunks={token_count} | "
                f"max_tokens={max_tokens} | "
                f"creative={is_creative_or_long}"
            )

            if self._event_bus:
                from src.core.events import Event
                self._event_bus.publish(Event(event_name="NOMAD_REPLY", source="Conversation", payload={"text": full_reply}))
        else:
            opts.extra["bypass_thinking"] = True
            res = self._llm.generate(user_text, system_prompt=sys_prompt, options=opts)
            if res.success:
                full_reply = res.text
                sentences = self._split_into_sentences(full_reply)
                for sentence in sentences:
                    is_sent_loop, s_pattern = rep_detector.check_sentence(sentence)
                    if is_sent_loop:
                        logger.warning(f"Pathological sentence loop in non-stream: '{s_pattern}'. Halting synthesis.")
                        break
                    queued = self._queue_sentence_synthesis(sentence, context_data, active_turn_id)
                    if queued and tts_first_chunk_ms is None:
                        tts_first_chunk_ms = (time.perf_counter() - t_turn_start) * 1000.0
                total_turn_ms = (time.perf_counter() - t_turn_start) * 1000.0
                self.last_turn_metrics = {
                    "turn_id": active_turn_id,
                    "route": route.name,
                    "llm_ttft_ms": round((time.perf_counter() - t_gen_start) * 1000.0, 2),
                    "tts_first_chunk_ms": round(tts_first_chunk_ms, 2) if tts_first_chunk_ms is not None else 0.0,
                    "total_turn_ms": round(total_turn_ms, 2),
                }
                if self._event_bus:
                    from src.core.events import Event
                    self._event_bus.publish(Event(event_name="NOMAD_REPLY", source="Conversation", payload={"text": full_reply}))
                yield full_reply
            else:
                total_turn_ms = (time.perf_counter() - t_turn_start) * 1000.0
                self.last_turn_metrics = {
                    "turn_id": active_turn_id,
                    "route": route.name,
                    "llm_ttft_ms": 0.0,
                    "tts_first_chunk_ms": 0.0,
                    "total_turn_ms": round(total_turn_ms, 2),
                }
                yield f"Error: {res.error}"
                full_reply = ""

        if full_reply.strip():
            self._history.append({"role": "assistant", "content": full_reply})
            
        # 4. Queue background extraction if configured
        extraction_enabled = self._config.get("memory.extraction.enabled", False)
        voice_mode = self._config.get("speech.voice_mode.enabled", False)
        if extraction_enabled and self._extractor and not voice_mode:
            logger.info("Queuing background memory extraction.")
            self._extractor.submit(self._history.copy(), self._session_id)
        elif voice_mode:
            logger.info("Memory extraction deferred (Voice mode active).")
            
        if self._presence and not speech_enabled:
            from src.core.presence import PresenceState
            self._presence.set_state(PresenceState.IDLE, reason="Reply generation complete (no TTS)")
            
        return full_reply

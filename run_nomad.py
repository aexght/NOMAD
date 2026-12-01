"""
Project Nomad — Production Runtime Launcher

Starts the complete offline companion stack:
- Desktop Shape Presence UI (Tkinter)
- Background Voice Orchestrator (VAD + Faster-Whisper + Wake Word)
- Offline Speaker Verification
- Conversational LLM Engine (Qwen3-4B via llama.cpp)
- Offline TTS (Kokoro)
- Episodic Memory & Knowledge Retrieval

Usage in PowerShell:
    python run_nomad.py

Options:
    python run_nomad.py --no-ui     # Run without desktop floating shape dot
    python run_nomad.py --debug     # Enable verbose debug logs
"""

import sys
import time
import signal
import argparse
import logging
from pathlib import Path

# Ensure project root is in sys.path
project_root = Path(__file__).resolve().parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.core.launcher import Launcher


import ctypes

def _acquire_single_instance_lock():
    """Ensure only one instance of Nomad is running via a Windows Mutex."""
    if sys.platform == "win32":
        mutex_name = "Global\\ProjectNomadSingleInstance"
        mutex = ctypes.windll.kernel32.CreateMutexW(None, False, mutex_name)
        last_error = ctypes.windll.kernel32.GetLastError()
        
        # ERROR_ALREADY_EXISTS is 183
        if last_error == 183:
            print("\n[ERROR] Project Nomad is already running in the background.")
            print("        Please close the existing instance or use 'Stop-Process -Name \"python*\"' before launching again.\n")
            sys.exit(1)
            
        # Keep a reference to the mutex so it isn't garbage collected and released
        return mutex
    return None


def main():
    _mutex = _acquire_single_instance_lock()
    
    parser = argparse.ArgumentParser(description="Launch Project Nomad Offline Voice Companion")
    parser.add_argument("--no-ui", action="store_true", help="Disable the floating shape desktop presence UI.")
    parser.add_argument("--debug", action="store_true", help="Enable verbose DEBUG level logging.")
    parser.add_argument("--no-voice", action="store_true", help="Disable voice listening loop (text/testing mode).")
    args = parser.parse_args()

    launcher = Launcher()

    if args.no_ui:
        launcher._config.set("ui.enabled", False)
    if args.no_voice:
        launcher._config.set("speech.voice_mode.enabled", False)

    # Configure LoggerManager and thread-safe root logging
    from src.core.logger import LoggerManager, SafeConsoleHandler
    if args.debug:
        launcher._config.set("logging.level", "DEBUG")
        launcher._config.set("logging.console_level", "DEBUG")
    else:
        launcher._config.set("logging.console_level", "WARNING")
    LoggerManager.setup(launcher._config)

    root_logger = logging.getLogger()
    for h in root_logger.handlers[:]:
        root_logger.removeHandler(h)
    root_console = SafeConsoleHandler()
    root_console.setLevel(logging.DEBUG if args.debug else logging.WARNING)
    root_console.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
    root_logger.addHandler(root_console)
    root_logger.setLevel(logging.DEBUG if args.debug else logging.WARNING)

    logger = LoggerManager.get_logger("App")

    logger.info("Initializing and bootstrapping Nomad runtime stack...")
    stack = launcher.start()

    import datetime
    import traceback

    def log_fatal(stage: str, e: BaseException):
        logs_dir = Path("logs")
        logs_dir.mkdir(exist_ok=True)
        with open(logs_dir / "fatal_startup_crash.txt", "a", encoding="utf-8") as f:
            f.write(f"\n[{datetime.datetime.now().isoformat()}] FATAL CRASH at stage: {stage}\n")
            f.write(traceback.format_exc())
            f.write("\n" + "="*80 + "\n")

    def diagnostic_excepthook(exc_type, exc_value, exc_traceback):
        if issubclass(exc_type, KeyboardInterrupt):
            sys.__excepthook__(exc_type, exc_value, exc_traceback)
            return
        
        logs_dir = Path("logs")
        logs_dir.mkdir(exist_ok=True)
        with open(logs_dir / "fatal_startup_crash.txt", "a", encoding="utf-8") as f:
            f.write(f"\n[{datetime.datetime.now().isoformat()}] FATAL CRASH at stage: UNCAUGHT_EXCEPTION\n")
            traceback.print_exception(exc_type, exc_value, exc_traceback, file=f)
            f.write("\n" + "="*80 + "\n")
            
        sys.__excepthook__(exc_type, exc_value, exc_traceback)

    sys.excepthook = diagnostic_excepthook

    current_stage = "AFTER_LAUNCHER_START"
    try:
        current_stage = "BUILDING_COMPONENTS_STATUS"
        voice_cfg = stack.config.get("speech.tts.voice", "af_nicole")
        tts_desc = f"Kokoro ONNX ({voice_cfg}, 24kHz)"

        active_pers = stack.config.get("personality.active", "nomad")
        components_status = {
            "ConfigManager": "Loaded (config/settings.json)",
            "Personality": f"{active_pers} (personalities/{active_pers}.json)",
            "Storage & Memory": "Ready (SQLite episodic store)",
            "User Profile": f"{stack.user_profile.name if stack.user_profile else 'User'}",
            "LLM Engine": "Qwen3-4B-Q4_K_M (llama.cpp, int4, 4 threads)",
            "Speech Recognition": f"Faster-Whisper ({stack.config.get('speech.stt.model', 'base')})",
            "Speech Synthesis": tts_desc,
            "Audio I/O": "SoundDevice (16kHz in, 24kHz out)",
            "Speaker Verifier": f"Active (threshold: {stack.speaker_verifier.threshold if stack.speaker_verifier else '0.82'})",
            "Presence Surface": "Active (Tkinter desktop overlay)" if stack.presence_surface else "Disabled",
        }

        current_stage = "PRINTING_STARTUP_BANNER"
        if stack.terminal_observer:
            try:
                stack.terminal_observer.print_startup_banner(components_status)
            except Exception as banner_err:
                logger.warning(f"Could not render startup banner: {banner_err}")

        current_stage = "SETTING_UP_SIGNALS"
        is_stopping = False

        def handle_exit(sig=None, frame=None):
            nonlocal is_stopping
            if not is_stopping:
                is_stopping = True
                if stack.terminal_observer:
                    stack.terminal_observer._unsubscribe_events()
                try:
                    stack.shutdown()
                except Exception as e:
                    logger.error(f"Error during shutdown: {e}")
                if stack.terminal_observer:
                    stack.terminal_observer.print_shutdown()
                sys.exit(0)

        signal.signal(signal.SIGINT, handle_exit)
        if hasattr(signal, "SIGBREAK"):
            signal.signal(signal.SIGBREAK, handle_exit)

        current_stage = "ENTERING_KEEP_ALIVE_LOOP"
        # Keep main thread alive
        try:
            while not is_stopping:
                time.sleep(0.5)
        except KeyboardInterrupt:
            handle_exit()

    except Exception as e:
        log_fatal(current_stage, e)
        sys.exit(1)


if __name__ == "__main__":
    main()

import os
import shutil
import socket
import ssl
import subprocess
import threading
import time
import wave
from pathlib import Path


THAI_STORY_VOICE = "th-TH-NiwatNeural"
THAI_STORY_RATE = "-20%"
THAI_STORY_PITCH = "-2Hz"
THAI_PIPER_LENGTH_SCALE = 1.15
THAI_PIPER_SENTENCE_SILENCE = 0.4

_piper_voice = None
_piper_voice_path = None
_piper_voice_lock = threading.Lock()
_edge_tts_check_lock = threading.Lock()
_edge_tts_checked_at = 0.0
_edge_tts_is_available = False


def edge_tts_available(timeout: float = 1.5, cache_seconds: float = 15.0) -> bool:
    global _edge_tts_checked_at, _edge_tts_is_available
    with _edge_tts_check_lock:
        now = time.monotonic()
        if _edge_tts_checked_at and now - _edge_tts_checked_at < cache_seconds:
            return _edge_tts_is_available

        try:
            connection = socket.create_connection(
                ("speech.platform.bing.com", 443),
                timeout=timeout,
            )
            with connection:
                with ssl.create_default_context().wrap_socket(
                    connection,
                    server_hostname="speech.platform.bing.com",
                ):
                    pass
            _edge_tts_is_available = True
        except (OSError, ssl.SSLError):
            _edge_tts_is_available = False
        _edge_tts_checked_at = time.monotonic()
        return _edge_tts_is_available


def wav_has_audio(wav_path: str) -> bool:
    try:
        with wave.open(wav_path, "rb") as wav_file:
            return wav_file.getnframes() > 0
    except (EOFError, OSError, wave.Error):
        return False


def estimate_wav_timing(wav_path: str, text: str):
    try:
        with wave.open(wav_path, "rb") as wav_file:
            frames = wav_file.getnframes()
            rate = wav_file.getframerate() or 16000
            total_ms = int((frames / rate) * 1000)
    except (EOFError, OSError, wave.Error):
        total_ms = max(800, len(text) * 90)
    words = [word for word in text.split() if word] or [text]
    step_ms = max(120, total_ms // max(1, len(words)))
    timings = []
    current_ms = 0
    for word in words:
        duration_ms = min(step_ms, max(80, total_ms - current_ms))
        if duration_ms <= 0:
            break
        timings.append((current_ms, duration_ms, word))
        current_ms += duration_ms
    return timings


def synthesize_fallback_wav(text: str, wav_path: str, language_code: str) -> bool:
    language_code = language_code.strip().lower().replace("_", "-")
    if language_code in ("thai", "thailand"):
        language_code = "th"
    else:
        language_code = language_code.split("-", maxsplit=1)[0]

    piper_model = (
        os.getenv("PIPER_MODEL_TH")
        if language_code == "th"
        else os.getenv("PIPER_MODEL_EN")
    ) or os.getenv("PIPER_MODEL_PATH")
    if not piper_model and language_code == "th":
        local_data_dir = Path(
            os.getenv("LOCALAPPDATA", str(Path.home() / ".local" / "share"))
        )
        piper_model = str(
            local_data_dir
            / "step_voice_llm"
            / "voices"
            / "th_TH-tsync2-medium.onnx"
        )

    if piper_model and os.path.exists(piper_model):
        try:
            from piper_tts import PiperVoice
            from piper_tts.config import SynthesisConfig

            global _piper_voice, _piper_voice_path
            with _piper_voice_lock:
                if _piper_voice_path != piper_model:
                    _piper_voice = PiperVoice.load(piper_model)
                    _piper_voice_path = piper_model
                voice = _piper_voice
            with wave.open(wav_path, "wb") as wav_file:
                voice.synthesize_wav(
                    text,
                    wav_file,
                    syn_config=SynthesisConfig(
                        length_scale=THAI_PIPER_LENGTH_SCALE,
                        sentence_silence=THAI_PIPER_SENTENCE_SILENCE,
                    ),
                )
            if wav_has_audio(wav_path):
                print(f"[TTS] Using Piper voice model: {Path(piper_model).name}")
                return True
            print("[TTS] Piper created an empty WAV file.")
        except ImportError:
            piper_bin = shutil.which("piper")
            if piper_bin:
                proc = subprocess.run(
                    [piper_bin, "--model", piper_model, "--output_file", wav_path],
                    input=text.encode("utf-8"),
                    capture_output=True,
                    check=False,
                )
                if proc.returncode == 0 and wav_has_audio(wav_path):
                    print(f"[TTS] Using Piper voice model: {Path(piper_model).name}")
                    return True
                if proc.stderr:
                    error_text = proc.stderr.decode(errors="replace").strip()
                    print(f"[TTS] Piper CLI failed: {error_text}")
        except Exception as error:
            print(f"[TTS] Piper failed: {error}")

    if language_code == "th":
        return False

    try:
        import pyttsx3

        engine = pyttsx3.init()
        engine.setProperty("rate", 135)
        engine.save_to_file(text, wav_path)
        engine.runAndWait()
        if wav_has_audio(wav_path):
            return True
        print("[TTS] pyttsx3 created an empty WAV file; no local voice is available.")
    except Exception as error:
        print(f"[TTS] pyttsx3 failed: {error}")
    return False

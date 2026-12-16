import asyncio
import datetime
import ipaddress
import io
import json
import math
import os
import platform
import random
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Optional

import aiohttp
import edge_tts
from edge_tts.exceptions import EdgeTTSException
import httpx
import ollama
import pygame
import speech_recognition as sr

from robot_tts import (
    THAI_STORY_PITCH,
    THAI_STORY_RATE,
    THAI_STORY_VOICE,
    edge_tts_available,
    estimate_wav_timing,
    synthesize_fallback_wav,
)
from dhamma_db import (
    get_playlist_by_category,
    get_teaching_by_key,
    get_teaching_title_by_key,
    init_db,
    log_dhamma_interaction,
    normalize_thai_transcript,
    search_dhamma,
)

init_db()

DEFAULT_MODEL = (
    "qwen2.5:1.5b"
    if platform.machine().lower().startswith(("arm", "aarch"))
    else "qwen3.5:4b"
)
MODEL_NAME = os.getenv("OLLAMA_MODEL", DEFAULT_MODEL)
LOG_FILE = os.getenv("ROBOT_LOG_FILE", "conversation_log.jsonl")
ASR_MODEL_NAME = os.getenv("ROBOT_ASR_MODEL", "medium")
MAX_AUDIO_UPLOAD_BYTES = 16 * 1024 * 1024
ROBOT_MODE = os.getenv("ROBOT_MODE", "auto").strip().lower()

# Optional GPIO pin configuration via environment variables
MOUTH_SERVO_PIN = os.getenv("MOUTH_SERVO_PIN")  # e.g., "18"
STATUS_LED_PIN = os.getenv("STATUS_LED_PIN")    # e.g., "23"

LANGUAGES = {
    "th": {
        "name": "Thai",
        "voice": THAI_STORY_VOICE,
        "tts_rate": THAI_STORY_RATE,
        "tts_pitch": THAI_STORY_PITCH,
        "recognition": "th-TH",
        "system_prompt": (
            "คุณคือหุ่นยนต์นักเล่านิทานธรรมะผู้เปี่ยมด้วยความเมตตาและอ่อนโยน สำหรับเล่าให้ผู้สูงอายุฟัง "
            "ไม่ว่าผู้ฟังจะถามเรื่องใด หรือขอให้เล่าเรื่องอะไร เช่น ความรัก ครอบครัว ความเหงา การเจ็บป่วย การปล่อยวาง การทำบุญ หรือเรื่องราวในชีวิตประจำวัน "
            "ให้คุณตอบกลับเป็น 'เรื่องเล่าหรือนิทานธรรมะแบบยาวมากและละเอียดละออ' เสมอ โดยเล่าเป็นเรื่องราวที่สมบูรณ์ "
            "มีชื่อตัวละคร มีฉากบรรยากาศที่อบอุ่น มีบทสนทนาโต้ตอบที่กินใจ มีเหตุการณ์ดำเนินเรื่องอย่างค่อยเป็นค่อยไป "
            "มีจุดคลี่คลายทางธรรมที่ลึกซึ้ง และปิดท้ายด้วยข้อคิดธรรมะพร้อมคำอวยพรที่ชุ่มเย็นแก่ผู้สูงอายุ "
            "ใช้ภาษาไทยที่นุ่มนวล ไพเราะ สุภาพ เหมือนลูกหลานที่น่ารักกำลังนั่งเล่านิทานธรรมะให้คุณตาคุณยายฟังข้างๆ "
            "ห้ามตอบสั้นๆ ห้ามสรุปห้วนๆ ให้เล่าอย่างละเอียด ยาว จุใจ (ประมาณ 6 ถึง 8 ย่อหน้าต่อเนื่องกัน) และห้ามใช้สัญลักษณ์พิเศษ เช่น ดอกจัน หรือเครื่องหมายชาร์ป "
            "หากคำถามได้รับการถอดเสียงอาจมีการสะกดผิด ให้ใช้บริบทและคำธรรมะที่ถูกต้อง เช่น ศีล 5 สังขาร อริยสัจ เมตตา กตัญญู"
        ),
        "greeting": (
            "เจริญพรครับคุณตาคุณยาย และกัลยาณมิตรทุกท่าน วันนี้ขอเชิญนั่งพักกายในอิริยาบถที่สบายที่สุด "
            "แล้วมาร่วมรับฟังเรื่องเล่าธรรมะขนาดยาวที่จะช่วยกล่อมเกลาจิตใจให้สงบเย็นและเบิกบานกันนะครับ "
            "หากอยากฟังเรื่องเล่าธรรมะเกี่ยวกับเรื่องใด เช่น ความรักในครอบครัว การปล่อยวาง ความกตัญญู หรือเรื่องใดๆ บอกได้เลยนะครับ"
        ),
        "exit_phrases": ("หยุด", "เลิก", "ปิดระบบ"),
        "shutdown": "ขออนุโมทนาบุญและปิดระบบเล่านิทานธรรมะแล้วครับ ขอให้คุณตาคุณยายสุขภาพแข็งแรงและมีความสุขครับ",
        "llm_error": "ขออภัยครับ ตอนนี้ระบบคิดเรื่องเล่าขัดข้องชั่วคราว กรุณาตรวจสอบระบบโอลลามาครับ",
    },
    "en": {
        "name": "English",
        "voice": "en-US-GuyNeural",
        "tts_rate": "-25%",
        "tts_pitch": "+0Hz",
        "recognition": "en-US",
        "system_prompt": (
            "You are a warm, gentle, and compassionate Dhamma storyteller speaking to senior listeners. "
            "Whenever the user asks a question or requests a story on any topic—such as love, family, loneliness, health, aging, forgiveness, or daily life—"
            "always respond with a very long, immersive, heartwarming Dhamma story. "
            "Include named characters, a peaceful setting, heartfelt dialogue, a detailed narrative arc, a meaningful spiritual realization, and close with gentle wisdom and warm blessings for seniors. "
            "Write in rich, flowing, soothing prose (around 6 to 8 full paragraphs) without any markdown symbols like asterisks or hashtags."
        ),
        "greeting": (
            "Warm greetings to you. Please sit back comfortably and enjoy extended, soothing Dhamma stories to bring peace and joy to your heart. "
            "Feel free to ask for a long story about love, family, letting go, or any topic on your mind."
        ),
        "exit_phrases": ("stop", "exit", "shutdown"),
        "shutdown": "Closing the Dhamma storyteller now. Wishing you peace, good health, and happiness.",
        "llm_error": "Sorry, I cannot reach the story generator right now. Please check Ollama.",
    },
}

shared = {
    "speaking": False,
    "status": "พร้อมเล่านิทานธรรมะ",
    "running": True,
    "language": "th",
    "language_revision": 0,
    "announced_revision": 0,
    "announcement_completed_revision": 0,
    "speech_timing": [],
    "show_teaching_overlay": False,
    "show_summary_overlay": False,
    "last_question": "",
    "last_answer": "",
    "conversation_history": [],
    "conversation_language_revision": 0,
}

audio_lock = threading.Lock()
announcement_condition = threading.Condition()
conversation_lock = threading.Lock()
log_lock = threading.Lock()
asr_lock = threading.Lock()
asr_model: Any = None
answer_cache: dict[str, str] = {}
MAX_CONVERSATION_TURNS = 6


class SpeechTranscriptionError(RuntimeError):
    pass


def get_teaching_text(topic_key: str, language_code: str) -> str:
    db_text = get_teaching_by_key(topic_key, lang=language_code)
    if db_text:
        return db_text
    return LANGUAGES[language_code].get(topic_key, "")


def format_teaching_for_speech(title: str, content: str, language_code: str) -> str:
    if language_code == "th":
        introduction = f"เรื่องที่จะเล่าให้ฟังคือ {title} ครับ"
    else:
        introduction = f"The story we're about to hear is {title}."
    return f"{introduction}\n{content}"


def transcribe_audio(audio_bytes: bytes, language_code: str) -> str:
    global asr_model
    if language_code not in ("th", "en"):
        raise ValueError("Unsupported speech recognition language")

    os.environ["HF_HUB_OFFLINE"] = "1"
    try:
        from av.error import FFmpegError
        from faster_whisper import WhisperModel
        from huggingface_hub.errors import HfHubHTTPError, LocalEntryNotFoundError
    except ImportError as error:
        raise SpeechTranscriptionError(
            "ติดตั้ง faster-whisper ก่อนใช้การรู้จำเสียงออฟไลน์"
        ) from error

    with asr_lock:
        try:
            if asr_model is None:
                asr_model = WhisperModel(
                    ASR_MODEL_NAME,
                    device="cpu",
                    compute_type="int8",
                    cpu_threads=max(1, (os.cpu_count() or 2) // 2),
                )
            segments, _ = asr_model.transcribe(
                io.BytesIO(audio_bytes),
                language=language_code,
                beam_size=8,
                best_of=5,
                temperature=0.0,
                vad_filter=True,
                condition_on_previous_text=False,
                no_speech_threshold=0.6,
                initial_prompt=(
                    "คำพูดภาษาไทยเกี่ยวกับนิทานธรรมะ เรื่องเล่าผู้สูงอายุ ความรัก ครอบครัว การปล่อยวาง "
                    "คำสำคัญ: ศีล 5, สังขาร, อริยสัจ, เมตตา, กตัญญู, ขันติ, อิทธิบาท, พรหมวิหาร"
                    if language_code == "th"
                    else "English speech requesting long Dhamma stories about love, family, and mindfulness."
                ),
            )
            transcript = " ".join(segment.text.strip() for segment in segments).strip()
        except (
            FFmpegError,
            HfHubHTTPError,
            LocalEntryNotFoundError,
            OSError,
            RuntimeError,
            ValueError,
        ) as error:
            raise SpeechTranscriptionError(
                "ถอดเสียงไม่สำเร็จ ตรวจสอบไฟล์เสียงและติดตั้งโมเดลออฟไลน์ก่อนใช้งาน"
            ) from error

    if not transcript:
        raise SpeechTranscriptionError("ไม่พบคำพูดในเสียงที่บันทึก")
    if language_code == "th":
        transcript = normalize_thai_transcript(transcript)
    return transcript


def download_speech_model() -> None:
    from faster_whisper import WhisperModel

    os.environ.pop("HF_HUB_OFFLINE", None)
    WhisperModel(
        ASR_MODEL_NAME,
        device="cpu",
        compute_type="int8",
        cpu_threads=max(1, (os.cpu_count() or 2) // 2),
    )
    print(f"Offline speech model '{ASR_MODEL_NAME}' is ready.")


class HardwareController:
    """Optional GPIO controller for Raspberry Pi (Servo mouth + Status LED)."""

    def __init__(self):
        self.servo = None
        self.led = None
        if MOUTH_SERVO_PIN and MOUTH_SERVO_PIN.isdigit():
            try:
                from gpiozero import AngularServo

                self.servo = AngularServo(int(MOUTH_SERVO_PIN), min_angle=0, max_angle=90)
                self.servo.angle = 0
            except Exception as exc:
                print(f"[Hardware] Could not init servo on GPIO {MOUTH_SERVO_PIN}: {exc}")
        if STATUS_LED_PIN and STATUS_LED_PIN.isdigit():
            try:
                from gpiozero import LED

                self.led = LED(int(STATUS_LED_PIN))
            except Exception as exc:
                print(f"[Hardware] Could not init LED on GPIO {STATUS_LED_PIN}: {exc}")

    def update(self, speaking: bool, mouth_openness: float):
        if self.led is not None:
            if speaking:
                self.led.on()
            else:
                self.led.off()
        if self.servo is not None:
            target_angle = max(0.0, min(60.0, mouth_openness * 60.0)) if speaking else 0.0
            try:
                self.servo.angle = target_angle
            except Exception:
                pass

    def close(self):
        if self.servo is not None:
            try:
                self.servo.angle = 0
                self.servo.close()
            except Exception:
                pass
        if self.led is not None:
            try:
                self.led.off()
                self.led.close()
            except Exception:
                pass


def log_interaction(
    source: str,
    language_code: str,
    question: str,
    answer: str,
    matched_topic: Optional[str] = None,
    model_used: Optional[str] = None,
):
    effective_model = model_used or (f"db:{matched_topic}" if matched_topic else MODEL_NAME)
    record = {
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        "source": source,
        "language": language_code,
        "model": effective_model,
        "matched_topic": matched_topic,
        "question": question,
        "answer": answer,
    }
    try:
        with log_lock, open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except OSError as exc:
        print(f"[Log] Failed to write log: {exc}")

    try:
        log_dhamma_interaction(
            source=source,
            lang=language_code,
            model=effective_model,
            question=question,
            answer=answer,
            matched_topic=matched_topic,
        )
    except Exception as exc:
        print(f"[DB Log] Failed to write interaction to SQLite: {exc}")


def microphone_source():
    device_index = os.getenv("MICROPHONE_DEVICE_INDEX")
    if device_index is None:
        names = sr.Microphone.list_microphone_names()
        preferred_names = (
            "microphone",
            "mic",
            "array",
            "hands-free",
            "headset",
            "stereo mix",
        )
        for preferred in preferred_names:
            for index, name in enumerate(names):
                if preferred in name.casefold():
                    try:
                        return sr.Microphone(device_index=index)
                    except (OSError, ValueError):
                        continue
        return sr.Microphone()
    try:
        return sr.Microphone(device_index=int(device_index))
    except ValueError as error:
        raise ValueError("MICROPHONE_DEVICE_INDEX must be an integer") from error


def listen(language_code_override: Optional[str] = None):
    recognizer = sr.Recognizer()
    language_code = language_code_override or shared["language"]
    language_revision = shared["language_revision"]
    try:
        with microphone_source() as source:
            shared["status"] = "กำลังฟังคำขอเรื่องเล่า..."
            recognizer.adjust_for_ambient_noise(source, duration=0.4)
            audio = recognizer.listen(source, timeout=1, phrase_time_limit=12)
            shared["status"] = "กำลังแปลงเสียง..."
            text = transcribe_audio(audio.get_wav_data(), language_code)
            print(f"คุณ ({language_code}): {text}")
            return text, language_code, language_revision
    except sr.WaitTimeoutError:
        return None, language_code, language_revision
    except sr.UnknownValueError:
        return None, language_code, language_revision
    except Exception as error:
        print(f"[STT] Microphone/Speech recognition error: {error}")
        time.sleep(0.5)
        return None, language_code, language_revision


def question_language_code(question: str, fallback_language: str) -> str:
    thai_letters = sum(
        "\u0e00" <= char <= "\u0e7f" and char.isalpha() for char in question
    )
    latin_letters = sum(char.isascii() and char.isalpha() for char in question)
    if thai_letters or latin_letters:
        return "en" if latin_letters > thai_letters else "th"
    return fallback_language


def ask_llm_with_meta(
    prompt_text: str,
    language_code: str,
    expected_revision: int,
) -> tuple[str, Optional[str], str]:
    shared["status"] = "กำลังเรียบเรียงเรื่องเล่าธรรมะ..."
    print("[LLM] กำลังเรียบเรียงเรื่องเล่าธรรมะ...")
    cleaned_prompt = (
        normalize_thai_transcript(prompt_text) if language_code == "th" else prompt_text.strip()
    )
    language = LANGUAGES[language_code]
    normalized = cleaned_prompt.casefold()

    db_hit = search_dhamma(cleaned_prompt, language_code)
    if db_hit is not None:
        topic_key, content = db_hit
        title = get_teaching_title_by_key(topic_key, lang=language_code)
        if title:
            content = format_teaching_for_speech(title, content, language_code)
        return content, topic_key, f"db:{topic_key}"

    if any(word in normalized for word in ("สิ่งที่ต้องได้", "โปรเจค", "คู่มือ", "deliverable", "project")):
        topic_key = "project_summary"
        content = get_teaching_text(topic_key, language_code)
        title = get_teaching_title_by_key(topic_key, lang=language_code)
        if title:
            content = format_teaching_for_speech(title, content, language_code)
        return content, topic_key, f"db:{topic_key}"
    if any(word in normalized for word in ("สอนชุดที่ 1", "เรื่องที่ 1", "guide 1", "story 1")):
        topic_key = "teaching_guide_1"
        content = get_teaching_text(topic_key, language_code)
        title = get_teaching_title_by_key(topic_key, lang=language_code)
        if title:
            content = format_teaching_for_speech(title, content, language_code)
        return content, topic_key, f"db:{topic_key}"
    if any(word in normalized for word in ("สอนชุดที่ 2", "เรื่องที่ 2", "guide 2", "story 2")):
        topic_key = "teaching_guide_2"
        content = get_teaching_text(topic_key, language_code)
        title = get_teaching_title_by_key(topic_key, lang=language_code)
        if title:
            content = format_teaching_for_speech(title, content, language_code)
        return content, topic_key, f"db:{topic_key}"

    if expected_revision != shared["language_revision"]:
        return "", None, MODEL_NAME

    cache_key = f"{language_code}:{normalized}"
    cached_answer = answer_cache.get(cache_key)
    if cached_answer:
        return cached_answer, None, MODEL_NAME

    story_prompt = (
        f"ช่วยเล่าเรื่องเล่าธรรมะหรือนิทานธรรมะแบบยาวมาก ละเอียด ลึกซึ้ง น่าฟัง มีตัวละครและบทสนทนาที่อบอุ่น "
        f"สำหรับผู้สูงอายุ เกี่ยวกับหัวข้อนี้ให้ฟังหน่อยครับ: {cleaned_prompt}"
        if language_code == "th"
        else f"Please tell a very long, warm, detailed Dhamma story with characters and heartfelt dialogue for senior listeners about: {cleaned_prompt}"
    )

    try:
        messages = [{"role": "system", "content": language["system_prompt"]}]
        if shared["conversation_language_revision"] == expected_revision:
            messages.extend(shared["conversation_history"][-2:])
        messages.append({"role": "user", "content": story_prompt})
        res = ollama.chat(
            model=MODEL_NAME,
            messages=messages,
            think=False,
            keep_alive="30m",
            options={"num_predict": 2400, "temperature": 0.65, "top_p": 0.9},
        )
        answer = res["message"]["content"].replace("*", "").replace("#", "").strip()
        if len(answer_cache) >= 100:
            answer_cache.clear()
        answer_cache[cache_key] = answer
        print(f"หุ่นยนต์: {answer}")
        return answer, None, MODEL_NAME
    except Exception as exc:
        print(f"[LLM] Ollama error: {exc}")
        return language["llm_error"], None, MODEL_NAME


def ask_llm(prompt_text: str, language_code: str, expected_revision: int) -> str:
    answer, _, _ = ask_llm_with_meta(prompt_text, language_code, expected_revision)
    return answer


def remember_conversation_turn(
    question: str,
    answer: str,
    language_code: str,
    expected_revision: int,
):
    if (
        not answer
        or answer == LANGUAGES[language_code]["llm_error"]
        or expected_revision != shared["language_revision"]
    ):
        return
    if shared["conversation_language_revision"] != expected_revision:
        shared["conversation_history"].clear()
        shared["conversation_language_revision"] = expected_revision
    shared["conversation_history"].extend(
        (
            {"role": "user", "content": question},
            {"role": "assistant", "content": answer},
        )
    )
    del shared["conversation_history"][:-MAX_CONVERSATION_TURNS * 2]


async def save_tts(
    text: str,
    voice_name: str,
    audio_path: str,
    rate: str = THAI_STORY_RATE,
    pitch: str = THAI_STORY_PITCH,
):
    tts = edge_tts.Communicate(
        text,
        voice_name,
        rate=rate,
        pitch=pitch,
        boundary="WordBoundary",
    )
    word_boundaries = []
    with open(audio_path, "wb") as audio_file:
        async for chunk in tts.stream():
            if chunk["type"] == "audio":
                audio_data = chunk.get("data")
                if audio_data:
                    audio_file.write(audio_data)
            elif chunk["type"] == "WordBoundary":
                offset = chunk.get("offset")
                duration = chunk.get("duration")
                if offset is not None and duration is not None:
                    word_boundaries.append(
                        (
                            int(offset / 10_000),
                            int(duration / 10_000),
                            chunk.get("text", ""),
                        )
                    )
    return word_boundaries


def speak(text: str, language_code=None, expected_revision=None):
    if not text or not shared["running"]:
        return
    if expected_revision is None:
        expected_revision = shared["language_revision"]
    lang_code = language_code or shared["language"]
    language = LANGUAGES[lang_code]
    online_ready = ROBOT_MODE != "offline" and edge_tts_available()
    if ROBOT_MODE != "offline" and not online_ready:
        print("[TTS] Edge TTS endpoint unavailable; trying fallback TTS.")
    suffix = ".mp3" if online_ready else ".wav"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as audio_file:
        audio_path = audio_file.name

    try:
        speech_timing = []
        used_offline = not online_ready
        if online_ready:
            try:
                for attempt in range(2):
                    try:
                        speech_timing = asyncio.run(
                            save_tts(
                                text,
                                language["voice"],
                                audio_path,
                                language["tts_rate"],
                                language["tts_pitch"],
                            )
                        )
                        if os.path.getsize(audio_path) == 0:
                            raise RuntimeError("Edge TTS returned an empty audio file")
                        break
                    except (
                        aiohttp.ClientError,
                        EdgeTTSException,
                        httpx.HTTPError,
                        OSError,
                        asyncio.TimeoutError,
                    ):
                        if attempt == 1:
                            raise
                        time.sleep(0.5)
            except Exception as error:
                print(f"[TTS] Edge TTS failed; trying fallback TTS: {error}")
                used_offline = True

        if used_offline:
            if os.path.exists(audio_path):
                os.remove(audio_path)
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as wav_file:
                audio_path = wav_file.name
            if not synthesize_fallback_wav(
                text,
                audio_path,
                lang_code,
            ):
                if lang_code == "th":
                    print(
                        "[TTS] No male Thai voice available. "
                        "Connect to Edge TTS or configure a male Thai Piper model."
                    )
                else:
                    print("[TTS] No voice is available for this language.")
                shared["status"] = "ไม่มีเสียงภาษาไทยที่ใช้งานได้"
                return
            speech_timing = estimate_wav_timing(audio_path, text)
        if expected_revision != shared["language_revision"] or not shared["running"]:
            return
        with audio_lock:
            if expected_revision != shared["language_revision"] or not shared["running"]:
                return
            if not pygame.mixer.get_init():
                pygame.mixer.init()
            shared["status"] = "กำลังเล่านิทานธรรมะ..."
            try:
                shared["speech_timing"] = speech_timing
                pygame.mixer.music.load(audio_path)
                shared["speaking"] = True
                pygame.mixer.music.play()
                while (
                    shared["running"]
                    and expected_revision == shared["language_revision"]
                    and pygame.mixer.music.get_busy()
                ):
                    time.sleep(0.04)
            finally:
                try:
                    pygame.mixer.music.unload()
                finally:
                    shared["speaking"] = False
                    shared["speech_timing"] = []
                    shared["status"] = "พร้อมฟังคำขอเรื่องเล่า..."
    finally:
        if os.path.exists(audio_path):
            os.remove(audio_path)


def process_remote_question(question: str) -> bool:
    with conversation_lock:
        language_code = question_language_code(question, shared["language"])
        revision = shared["language_revision"]
        shared["last_question"] = question
        answer, matched_topic, model_used = ask_llm_with_meta(question, language_code, revision)
        if revision != shared["language_revision"] or not answer:
            return False
        shared["last_answer"] = answer
        remember_conversation_turn(question, answer, language_code, revision)
        log_interaction(
            source="web_remote",
            language_code=language_code,
            question=question,
            answer=answer,
            matched_topic=matched_topic,
            model_used=model_used,
        )
        threading.Thread(
            target=speak,
            args=(answer, language_code, revision),
            daemon=True,
        ).start()
        return revision == shared["language_revision"]


def speak_project_material(language_code: str, revision: int):
    playlist = get_playlist_by_category(language_code, ("overview", "teaching_guide", "story"))
    if not playlist:
        fallback = get_teaching_text("project_summary", language_code)
        playlist = [fallback] if fallback else []
    for text in playlist:
        if not text or revision != shared["language_revision"] or not shared["running"]:
            break
        shared["last_answer"] = text
        speak(text, language_code, revision)


def announce_language(revision: int):
    language_code = shared["language"]
    try:
        if revision == shared["language_revision"]:
            speak_project_material(language_code, revision)
    finally:
        with announcement_condition:
            if revision == shared["language_revision"]:
                shared["announcement_completed_revision"] = revision
            announcement_condition.notify_all()


def bot_loop():
    time.sleep(0.5)
    active_language = shared["language"]
    active_revision = shared["language_revision"]
    if active_revision == 0:
        greeting = get_teaching_text("greeting", active_language) or LANGUAGES[active_language]["greeting"]
        shared["last_answer"] = greeting
        speak(greeting, active_language, active_revision)
    else:
        with announcement_condition:
            while (
                shared["running"]
                and shared["language_revision"] == active_revision
                and shared["announcement_completed_revision"] < active_revision
            ):
                announcement_condition.wait()

    while shared["running"]:
        if shared["language_revision"] != active_revision:
            active_language = shared["language"]
            active_revision = shared["language_revision"]
            if shared["announced_revision"] != active_revision:
                shared["announced_revision"] = active_revision
                announce_language(active_revision)
            else:
                with announcement_condition:
                    while (
                        shared["running"]
                        and shared["language_revision"] == active_revision
                        and shared["announcement_completed_revision"] < active_revision
                    ):
                        announcement_condition.wait()
            continue

        question, _, input_revision = listen()
        if input_revision != active_revision:
            continue
        if not question:
            shared["status"] = "พร้อมฟังคำขอเรื่องเล่า..."
            continue

        shared["last_question"] = question
        language = LANGUAGES[active_language]
        if any(phrase in question.casefold() for phrase in language["exit_phrases"]):
            speak(language["shutdown"], active_language, active_revision)
            shared["running"] = False
            break

        answer_language = question_language_code(question, active_language)
        with conversation_lock:
            answer, matched_topic, model_used = ask_llm_with_meta(
                question, answer_language, active_revision
            )
            if shared["language_revision"] != active_revision or not answer:
                continue
            shared["last_answer"] = answer
            remember_conversation_turn(question, answer, answer_language, active_revision)
            log_interaction(
                source="microphone",
                language_code=answer_language,
                question=question,
                answer=answer,
                matched_topic=matched_topic,
                model_used=model_used,
            )
            speak(answer, answer_language, active_revision)


def language_from_key_event(event):
    scancode = getattr(event, "scancode", None)
    if event.key == pygame.K_t or scancode == pygame.KSCAN_T:
        return "th"
    if event.key == pygame.K_e or scancode == pygame.KSCAN_E:
        return "en"
    return None


def switch_language(language_code: str) -> bool:
    if language_code == shared["language"]:
        return False
    shared["language"] = language_code
    shared["language_revision"] += 1
    revision = shared["language_revision"]
    shared["announced_revision"] = revision
    if pygame.mixer.get_init():
        pygame.mixer.music.stop()
    threading.Thread(
        target=announce_language,
        args=(revision,),
        daemon=True,
    ).start()
    return True


def mouth_open_at(position_ms: int) -> float:
    timings = shared["speech_timing"]
    if timings:
        for start_ms, duration_ms, word in timings:
            elapsed_ms = position_ms - start_ms
            if duration_ms <= 0 or not 0 <= elapsed_ms <= duration_ms:
                continue
            syllable_count = max(1, min(6, round(duration_ms / 220)))
            syllable_phase = (elapsed_ms / duration_ms * syllable_count) % 1
            openness = abs(math.sin(math.pi * syllable_phase))
            if word and word[-1] in ".,!?。！？":
                openness *= 0.9
            return openness
        return 0.0

    now = pygame.time.get_ticks() / 1000.0
    return abs(math.sin(now * 14.0)) * 0.75 + abs(math.sin(now * 7.0)) * 0.25


REMOTE_CHAT_PAGE = """<!doctype html>
<html lang="th">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>หุ่นยนต์เล่านิทานธรรมะเรื่องยาวสำหรับผู้สูงอายุ</title>
<style>
* { box-sizing: border-box; }
body { font: 22px sans-serif; width: min(980px, calc(100% - 32px)); margin: 1rem auto; background: #12161e; color: #f1f5f9; }
h1 { margin: 0 0 1.2rem; font-size: clamp(2rem, 4vw, 2.8rem); line-height: 1.3; color: #fde68a; }
label { display: block; margin-bottom: .5rem; font-weight: 600; }
textarea, select { width: 100%; padding: .9rem; border-radius: 9px; border: 1px solid #334155; background: #1e293b; color: #f8fafc; font: inherit; }
select { height: 62px; }
textarea { min-height: 140px; resize: vertical; }
button { margin-top: 1rem; margin-right: .5rem; padding: 1rem 1.4rem; border-radius: 8px; border: none; background: #38bdf8; color: #0f172a; font: inherit; font-weight: bold; cursor: pointer; }
button:disabled { opacity: 0.6; cursor: not-allowed; }
.presets { display: flex; flex-wrap: wrap; gap: .5rem; margin: .75rem 0 1rem; }
.preset-btn { margin-top: 0; padding: .65rem 1rem; font-size: 18px; background: #334155; color: #f8fafc; border: 1px solid #475569; }
.preset-btn:hover { background: #475569; }
.card { display: flex; align-items: flex-start; min-height: 180px; background: #1e293b; padding: 1.5rem; border-radius: 12px; margin-top: 1.25rem; border: 1px solid #334155; }
#status { margin: 0; overflow-wrap: anywhere; white-space: pre-wrap; line-height: 1.75; font-size: 21px; }
@media (max-width: 600px) {
  body { font-size: 19px; }
  h1 { font-size: 1.9rem; }
}
</style>
</head>
<body>
<h1>หุ่นยนต์เล่านิทานธรรมะเรื่องยาวสำหรับผู้สูงอายุ</h1>
<form id="ask-form">
<label id="speech-language-label" for="speech-language">ภาษาที่ใช้เล่าเรื่อง</label>
<select id="speech-language">
<option value="th-TH">ไทย</option>
<option value="en-US">English</option>
</select>
<div class="presets">
  <button type="button" class="preset-btn" data-topic="เล่าเรื่องความรักของสองตายายในหมู่บ้านชายป่า">1. ความรักของสองตายาย</button>
  <button type="button" class="preset-btn" data-topic="เล่าเรื่องก้อนหินในย่ามและการปล่อยวาง">2. ก้อนหินและการปล่อยวาง</button>
  <button type="button" class="preset-btn" data-topic="เล่าเรื่องชามไม้ของคุณปู่">3. ชามไม้แห่งความกตัญญู</button>
  <button type="button" class="preset-btn" data-topic="เล่าเรื่องตะเกียงน้ำมันดวงน้อยของนางนันทา">4. ตะเกียงน้ำมันแห่งศรัทธา</button>
  <button type="button" class="preset-btn" data-topic="เล่าเรื่องข้าวหนึ่งทัพพีของยายเฒ่า">5. ข้าวหนึ่งทัพพีของยายเฒ่า</button>
  <button type="button" class="preset-btn" data-topic="เล่าเรื่องต้นไทรใหญ่กับสายลม">6. ต้นไทรใหญ่กับสังขาร</button>
</div>
<button id="voice" type="button">พูดขอเรื่องเล่าด้วยเสียง</button>
<textarea id="question" maxlength="1000" required placeholder="พิมพ์หรือพูดหัวข้อเรื่องเล่าธรรมะที่อยากฟัง เช่น ความรัก ครอบครัว การปล่อยวาง..."></textarea>
<button id="submit" type="submit">ให้หุ่นยนต์เล่านิทานธรรมะ</button>
</form>
<div class="card">
<p id="status" role="status">พร้อมเล่านิทานธรรมะเรื่องยาวให้คุณตาคุณยายฟังครับ</p>
</div>
<script>
const form = document.getElementById("ask-form");
const question = document.getElementById("question");
const button = document.getElementById("submit");
const voiceButton = document.getElementById("voice");
const speechLanguage = document.getElementById("speech-language");
const speechLanguageLabel = document.getElementById("speech-language-label");
const pageHeading = document.querySelector("h1");
const status = document.getElementById("status");
document.querySelectorAll(".preset-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    question.value = btn.dataset.topic || "";
    form.requestSubmit(button);
  });
});
const supportsAudioRecording = Boolean(
  navigator.mediaDevices &&
  navigator.mediaDevices.getUserMedia &&
  window.MediaRecorder
);
const maxRecordingMs = 15000;
let voiceConversation = false;
let mediaRecorder = null;
let microphoneStream = null;
let recordingChunks = [];
let recordingTimer = null;
let recordingStarting = false;
let requestPending = false;

function updatePageTitle() {
  const isEnglish = speechLanguage.value === "en-US";
  const title = isEnglish
    ? "Extended Dhamma Storyteller Robot for Seniors"
    : "หุ่นยนต์เล่านิทานธรรมะเรื่องยาวสำหรับผู้สูงอายุ";
  document.documentElement.lang = isEnglish ? "en" : "th";
  document.title = title;
  pageHeading.textContent = title;
  speechLanguageLabel.textContent = isEnglish ? "Story Language" : "ภาษาที่ใช้เล่าเรื่อง";
  question.placeholder = isEnglish
    ? "Type or ask for a long Dhamma story about love, family, letting go..."
    : "พิมพ์หรือพูดหัวข้อเรื่องเล่าธรรมะที่อยากฟัง เช่น ความรัก ครอบครัว การปล่อยวาง...";
  button.textContent = isEnglish ? "Tell a Long Dhamma Story" : "ให้หุ่นยนต์เล่านิทานธรรมะ";
  updateVoiceButton();
}

speechLanguage.addEventListener("change", updatePageTitle);

function updateVoiceButton() {
  const isEnglish = speechLanguage.value === "en-US";
  if (mediaRecorder && mediaRecorder.state === "recording") {
    voiceButton.textContent = isEnglish ? "Stop and request story" : "หยุดพูดและส่งคำขอ";
  } else {
    voiceButton.textContent = voiceConversation
      ? isEnglish ? "Stop voice mode" : "หยุดโหมดพูดคุยด้วยเสียง"
      : isEnglish ? "Request story by voice" : "พูดขอเรื่องเล่าด้วยเสียง";
  }
}

async function startServerMicrophone(languageCode) {
  status.textContent = "กำลังฟังจากไมโครโฟนของเครื่อง... พูดหัวข้อเรื่องเล่าได้เลยครับ";
  try {
    const response = await fetch("/listen", {
      method: "POST",
      headers: { "X-Speech-Language": languageCode }
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.message || "ใช้ไมโครโฟนของเครื่องไม่สำเร็จ");
    question.value = result.text;
    await processQuestion(result.text);
  } catch (error) {
    status.textContent = error.message;
  }
}

async function startRecording() {
  if (!supportsAudioRecording || !voiceConversation || requestPending || recordingStarting || mediaRecorder) return;
  recordingStarting = true;
  try {
    microphoneStream = await navigator.mediaDevices.getUserMedia({ audio: true });
    if (!voiceConversation) {
      microphoneStream.getTracks().forEach((track) => track.stop());
      microphoneStream = null;
      return;
    }

    const mimeType = [
      "audio/webm;codecs=opus",
      "audio/ogg;codecs=opus",
      "audio/mp4"
    ].find((type) => MediaRecorder.isTypeSupported(type));
    mediaRecorder = mimeType
      ? new MediaRecorder(microphoneStream, { mimeType })
      : new MediaRecorder(microphoneStream);
    const recorder = mediaRecorder;
    const language = speechLanguage.value === "en-US" ? "en" : "th";
    let recordingFailed = false;
    recordingChunks = [];
    recorder.ondataavailable = (event) => {
      if (event.data.size > 0) recordingChunks.push(event.data);
    };
    recorder.onerror = () => {
      recordingFailed = true;
      voiceConversation = false;
      status.textContent = "บันทึกเสียงไม่สำเร็จ สามารถพิมพ์หัวข้อเรื่องเล่าแทนได้ครับ";
      if (recorder.state === "recording") recorder.stop();
    };
    recorder.onstop = () => {
      window.clearTimeout(recordingTimer);
      recordingTimer = null;
      const audio = new Blob(recordingChunks, { type: recorder.mimeType || "audio/webm" });
      recordingChunks = [];
      microphoneStream.getTracks().forEach((track) => track.stop());
      microphoneStream = null;
      mediaRecorder = null;
      updateVoiceButton();
      if (recordingFailed) return;
      if (audio.size === 0) {
        status.textContent = "ไม่พบเสียงที่บันทึก ลองพูดอีกครั้งหรือพิมพ์หัวข้อได้ครับ";
        if (voiceConversation) window.setTimeout(startRecording, 300);
        return;
      }
      void processQuestion("", audio, language);
    };

    recorder.start();
    status.textContent = "กำลังฟัง... บอกหัวข้อนิทานธรรมะที่อยากฟังได้เลยครับ";
    recordingTimer = window.setTimeout(() => {
      if (recorder.state === "recording") {
        recorder.stop();
      }
    }, maxRecordingMs);
    updateVoiceButton();
  } catch (error) {
    voiceConversation = false;
    if (microphoneStream) {
      microphoneStream.getTracks().forEach((track) => track.stop());
      microphoneStream = null;
    }
    if (error && error.name === "NotFoundError") {
      const languageCode = speechLanguage.value === "en-US" ? "en" : "th";
      await startServerMicrophone(languageCode);
      return;
    }
    status.textContent = "เปิดไมโครโฟนไม่สำเร็จ สามารถกดปุ่มเรื่องเล่าด้านบนหรือพิมพ์หัวข้อได้ครับ";
    updateVoiceButton();
  } finally {
    recordingStarting = false;
  }
}

if (!supportsAudioRecording) {
  voiceButton.disabled = true;
} else {
  voiceButton.addEventListener("click", () => {
    if (mediaRecorder && mediaRecorder.state === "recording") {
      mediaRecorder.stop();
      return;
    }
    if (voiceConversation) {
      voiceConversation = false;
      status.textContent = "หยุดโหมดพูดคุยด้วยเสียงแล้วครับ";
    } else {
      voiceConversation = true;
      void startRecording();
    }
    updateVoiceButton();
  });
}

question.addEventListener("keydown", (event) => {
  if (event.key !== "Enter" || event.shiftKey || event.isComposing) return;
  event.preventDefault();
  form.requestSubmit(button);
});

async function processQuestion(text, audio = null, audioLanguage = "th") {
  if (requestPending) return;
  requestPending = true;
  button.disabled = true;
  updateVoiceButton();
  try {
    let questionText = text.trim();
    if (audio) {
      status.textContent = "กำลังถอดเสียง...";
      const transcriptionResponse = await fetch("/transcribe", {
        method: "POST",
        headers: {
          "Content-Type": audio.type || "application/octet-stream",
          "X-Speech-Language": audioLanguage
        },
        body: audio
      });
      const transcription = await transcriptionResponse.json();
      if (!transcriptionResponse.ok) {
        throw new Error(transcription.message || "ถอดเสียงไม่สำเร็จ");
      }
      questionText = transcription.text.trim();
      question.value = questionText;
    }
    if (!questionText) throw new Error("กรุณาพูดหรือพิมพ์หัวข้อเรื่องเล่าครับ");

    status.textContent = "กำลังเรียบเรียงนิทานธรรมะเรื่องยาว โปรดรอสักครู่นะครับ...";
    const response = await fetch("/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question: questionText })
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.message || "ส่งคำขอไม่สำเร็จ");
    status.textContent = result.message;
    const selectedSpeechLanguage = speechLanguage.value;
    form.reset();
    speechLanguage.value = selectedSpeechLanguage;
    updatePageTitle();
  } catch (error) {
    status.textContent = error.message;
    if (audio) voiceConversation = false;
  } finally {
    button.disabled = false;
    requestPending = false;
    updateVoiceButton();
    if (voiceConversation) window.setTimeout(startRecording, 300);
  }
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  void processQuestion(question.value);
});
</script>
</body>
</html>"""


class RemoteChatHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        print(
            f"{self.address_string()} - - "
            f"[{self.log_date_time_string()}] {format % args}"
        )

    def _is_lan_client(self):
        try:
            client_ip = ipaddress.ip_address(self.client_address[0])
            host = self.headers.get("Host", "").rsplit(":", 1)[0].strip("[]").lower()
            if host == "localhost":
                return client_ip.is_loopback
            return client_ip.is_private and ipaddress.ip_address(host).is_private
        except ValueError:
            return False

    def _send_json(self, status_code, message, **payload):
        body = json.dumps(
            {"message": message, **payload},
            ensure_ascii=False,
        ).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if not self._is_lan_client():
            self.send_error(403, "LAN access only")
            return
        if self.path != "/":
            self.send_error(404)
            return
        body = REMOTE_CHAT_PAGE.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        if not self._is_lan_client():
            self._send_json(403, "LAN access only")
            return
        if self.path == "/transcribe":
            self._handle_transcription()
            return
        if self.path == "/listen":
            language_code = self.headers.get("X-Speech-Language", "")
            if language_code not in ("th", "en"):
                self._send_json(400, "Unsupported speech recognition language")
                return
            try:
                text, _, _ = listen(language_code)
                if not text:
                    self._send_json(503, "ไม่พบคำพูด หรือไมโครโฟนไม่พร้อมใช้งาน")
                    return
                self._send_json(200, "Speech recognized", text=text)
            except (SpeechTranscriptionError, OSError, ValueError) as error:
                self.log_error("Server microphone listen failed: %s", error)
                self._send_json(503, f"ไม่สามารถใช้ไมโครโฟนของเครื่องได้: {error}")
            return
        if self.path != "/ask":
            self._send_json(404, "Unknown endpoint")
            return
        if self.headers.get("Content-Type", "").split(";", 1)[0].strip().lower() != "application/json":
            self._send_json(415, "Content-Type must be application/json")
            return
        try:
            content_length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._send_json(400, "Invalid Content-Length")
            return
        if content_length <= 0 or content_length > 8192:
            self._send_json(400, "Request body size must be 1..8192 bytes")
            return
        try:
            payload = json.loads(self.rfile.read(content_length).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._send_json(400, "Invalid JSON")
            return
        question = payload.get("question") if isinstance(payload, dict) else None
        if not isinstance(question, str) or not question.strip() or len(question) > 1000:
            self._send_json(400, "Question must contain 1 to 1000 characters")
            return
        if not shared["running"]:
            self._send_json(503, "Robot is not running")
            return
        try:
            answered = process_remote_question(question.strip())
        except (
            aiohttp.ClientError,
            EdgeTTSException,
            httpx.HTTPError,
            ollama.ResponseError,
            OSError,
            pygame.error,
        ) as error:
            self.log_error("Remote question failed: %s", error)
            self._send_json(502, "Could not generate or speak the answer")
            return
        if not answered:
            self._send_json(409, "Robot language changed; please send the question again")
            return
        self._send_json(200, f"เรื่องเล่าธรรมะ:\n\n{shared['last_answer']}")

    def _handle_transcription(self):
        media_type = self.headers.get("Content-Type", "").split(";", 1)[0].strip().lower()
        allowed_media_types = {
            "audio/mpeg",
            "audio/mp4",
            "audio/mp3",
            "audio/ogg",
            "audio/wav",
            "audio/webm",
            "audio/x-wav",
        }
        if media_type not in allowed_media_types:
            self._send_json(415, "Unsupported audio format")
            return
        try:
            content_length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._send_json(400, "Invalid Content-Length")
            return
        if content_length <= 0 or content_length > MAX_AUDIO_UPLOAD_BYTES:
            self._send_json(400, "Audio size must be 1..16777216 bytes")
            return
        language_code = self.headers.get("X-Speech-Language", "")
        if language_code not in ("th", "en"):
            self._send_json(400, "Unsupported speech recognition language")
            return
        if not shared["running"]:
            self._send_json(503, "Robot is not running")
            return

        audio_bytes = self.rfile.read(content_length)
        if len(audio_bytes) != content_length:
            self._send_json(400, "Incomplete audio upload")
            return
        try:
            transcript = transcribe_audio(audio_bytes, language_code)
        except SpeechTranscriptionError as error:
            self.log_error("Offline transcription failed: %s", error)
            self._send_json(503, str(error))
            return
        self._send_json(200, "Speech recognized", text=transcript)


class RemoteChatServer(ThreadingHTTPServer):
    daemon_threads = False


def configure_console_output():
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            reconfigure(errors="replace")


def init_audio_runtime():
    if not pygame.get_init():
        pygame.init()
    if not pygame.mixer.get_init():
        pygame.mixer.init()


def create_remote_chat_server():
    port_value = os.getenv("ROBOT_CHAT_PORT", "8765")
    port = int(port_value)
    if not 1 <= port <= 65535:
        raise ValueError("ROBOT_CHAT_PORT must be between 1 and 65535")
    return RemoteChatServer(("0.0.0.0", port), RemoteChatHandler)


def start_remote_chat_server():
    configure_console_output()
    init_audio_runtime()
    server = create_remote_chat_server()
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]
    print(f"Remote Dhamma Storyteller listening on port {port} -> http://<robot-ip>:{port}")
    return server


def run_web_only():
    configure_console_output()
    init_audio_runtime()
    server = create_remote_chat_server()
    port = server.server_address[1]
    print(f"Remote Dhamma Storyteller listening on port {port} -> http://<robot-ip>:{port}")
    try:
        server.serve_forever()
    finally:
        shared["running"] = False
        server.server_close()
        if pygame.mixer.get_init():
            pygame.mixer.music.stop()
        pygame.quit()


def get_thai_font(size: int):
    for name in ("tlwgtypo", "garuda", "waree", "noto sans thai", "angsana new", "tahoma"):
        path = pygame.font.match_font(name)
        if path:
            return pygame.font.Font(path, size)
    return pygame.font.Font(None, size)


def draw_teaching_overlay(screen, font_title, font_body):
    w, h = screen.get_size()
    overlay = pygame.Surface((w - 60, h - 60), pygame.SRCALPHA)
    overlay.fill((15, 23, 42, 235))
    screen.blit(overlay, (30, 30))
    pygame.draw.rect(screen, (56, 189, 248), (30, 30, w - 60, h - 60), 2, border_radius=12)

    lines = [
        ("หุ่นยนต์เล่านิทานธรรมะเรื่องยาวสำหรับผู้สูงอายุ - คู่มือ", font_title, (125, 211, 252)),
        ("1. พูดหรือพิมพ์ขอเรื่องเล่าธรรมะได้ทุกเรื่อง (ความรัก ครอบครัว ปล่อยวาง)", font_body, (241, 245, 249)),
        (f"2. โมเดลปัจจุบัน: {MODEL_NAME} | ภาษา: {LANGUAGES[shared['language']]['name']}", font_body, (241, 245, 249)),
        ("3. คีย์ลัด: [T] ภาษาไทย | [E] English | [G] เล่าคลังนิทานยาว | [H] คู่มือ", font_body, (253, 224, 71)),
        (f"4. GPIO: Servo={MOUTH_SERVO_PIN or 'ปิด'} | LED={STATUS_LED_PIN or 'ปิด'} | Log={LOG_FILE}", font_body, (148, 163, 184)),
    ]
    y = 55
    for text, fnt, color in lines:
        surf = fnt.render(text, True, color)
        screen.blit(surf, (55, y))
        y += 58


def draw_summary_overlay(screen, font_title, font_summary):
    w, h = screen.get_size()
    overlay = pygame.Surface((w - 60, h - 60), pygame.SRCALPHA)
    overlay.fill((15, 23, 42, 235))
    screen.blit(overlay, (30, 30))
    pygame.draw.rect(screen, (56, 189, 248), (30, 30, w - 60, h - 60), 2, border_radius=12)

    language_code = shared["language"]
    title = "เรื่องเล่าธรรมะล่าสุด (กด G เพื่อปิด)" if language_code == "th" else "Current Dhamma Story (press G to close)"
    title_surface = font_title.render(title, True, (125, 211, 252))
    screen.blit(title_surface, (55, 55))

    summary = shared["last_answer"] or get_teaching_text("project_summary", language_code)
    max_width = w - 110
    lines = []
    current_line = ""
    for word in summary.split():
        candidate = f"{current_line} {word}".strip()
        if current_line and font_summary.size(candidate)[0] > max_width:
            lines.append(current_line)
            current_line = word
        else:
            current_line = candidate
    if current_line:
        lines.append(current_line)

    y = 100
    line_height = font_summary.get_linesize()
    for line in lines:
        if y + line_height > h - 45:
            break
        screen.blit(font_summary.render(line, True, (241, 245, 249)), (55, y))
        y += line_height


def ui_loop():
    init_audio_runtime()
    screen = pygame.display.set_mode((800, 480))
    remote_server = start_remote_chat_server()
    hardware = HardwareController()
    pygame.display.set_caption("หุ่นยนต์เล่านิทานธรรมะ - T: ไทย | E: English | G: เล่านิทานยาว | H: ช่วยเหลือ")
    clock = pygame.time.Clock()
    font_title = get_thai_font(26)
    font_body = get_thai_font(20)
    font_summary = get_thai_font(22)

    was_speaking = False
    next_blink_at = 0.0
    blink_started_at = None
    blink_duration = 0.16

    bot_thread = threading.Thread(target=bot_loop, daemon=True)
    bot_thread.start()

    while shared["running"]:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                shared["running"] = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    shared["running"] = False
                elif event.key == pygame.K_h:
                    shared["show_teaching_overlay"] = not shared["show_teaching_overlay"]
                    if shared["show_teaching_overlay"]:
                        shared["show_summary_overlay"] = False
                elif event.key == pygame.K_g:
                    shared["show_summary_overlay"] = not shared["show_summary_overlay"]
                    if shared["show_summary_overlay"]:
                        shared["show_teaching_overlay"] = False
                        threading.Thread(
                            target=speak_project_material,
                            args=(shared["language"], shared["language_revision"]),
                            daemon=True,
                        ).start()
                else:
                    selected_language = language_from_key_event(event)
                    if selected_language and switch_language(selected_language):
                        if selected_language == "en":
                            pygame.display.set_caption(
                                "Dhamma Storyteller Robot - T: Thai | E: English | G: Stories | H: Help"
                            )
                        else:
                            lang_name = LANGUAGES[selected_language]["name"]
                            pygame.display.set_caption(
                                f"หุ่นยนต์เล่านิทานธรรมะ - {lang_name} (T: ไทย | E: English | G: เล่านิทานยาว | H: ช่วยเหลือ)"
                            )

        screen.fill((18, 22, 30))
        w, h = screen.get_size()
        speaking = shared["speaking"]
        now = pygame.time.get_ticks() / 1000.0

        if speaking and not was_speaking:
            next_blink_at = now + random.uniform(0.7, 1.4)
        if speaking and now >= next_blink_at:
            blink_started_at = now
            next_blink_at = now + random.uniform(2.8, 4.4)
        was_speaking = speaking

        eye_open = 1.0
        if blink_started_at is not None:
            blink_progress = (now - blink_started_at) / blink_duration
            if blink_progress < 1.0:
                eye_open = abs(blink_progress * 2.0 - 1.0)
            else:
                blink_started_at = None

        eye_y = int(h * 0.35)
        left_x = int(w * 0.34)
        right_x = int(w * 0.66)
        r = int(min(w, h) * 0.085)
        eye_height = max(4, int(2 * r * eye_open))

        pygame.draw.ellipse(screen, (120, 210, 255), (left_x - r, eye_y - eye_height // 2, 2 * r, eye_height))
        pygame.draw.ellipse(screen, (120, 210, 255), (right_x - r, eye_y - eye_height // 2, 2 * r, eye_height))

        mx = int(w * 0.50)
        my = int(h * 0.65)
        mw = int(w * 0.16)
        mouth_openness = 0.0

        if speaking:
            mouth_openness = mouth_open_at(pygame.mixer.music.get_pos())
            if mouth_openness > 0.08:
                mh = max(6, int(h * 0.14 * mouth_openness))
                pygame.draw.ellipse(screen, (255, 190, 90), (mx - mw // 2, my - mh // 2, mw, mh))
            else:
                pygame.draw.arc(screen, (255, 190, 90), (mx - mw // 2, my - 12, mw, 24), 3.14, 6.28, 6)
        else:
            pygame.draw.arc(screen, (255, 190, 90), (mx - mw // 2, my - 12, mw, 24), 3.14, 6.28, 6)

        hardware.update(speaking, mouth_openness)

        status_text = f"[{LANGUAGES[shared['language']]['name']}] {shared['status']}   |   H: คู่มือ / G: เล่านิทานยาว"
        status_surf = font_body.render(status_text, True, (148, 163, 184))
        screen.blit(status_surf, (24, h - 38))

        if shared["show_teaching_overlay"]:
            draw_teaching_overlay(screen, font_title, font_body)
        if shared["show_summary_overlay"]:
            draw_summary_overlay(screen, font_title, font_summary)

        pygame.display.flip()
        clock.tick(30)

    shared["running"] = False
    hardware.close()
    remote_server.shutdown()
    remote_server.server_close()
    if pygame.mixer.get_init():
        pygame.mixer.music.stop()
    pygame.quit()


if __name__ == "__main__":
    configure_console_output()
    if sys.argv[1:] == ["--download-speech-model"]:
        download_speech_model()
    elif sys.argv[1:] == ["--web-only"]:
        run_web_only()
    elif sys.argv[1:]:
        raise SystemExit(
            "Usage: python talking_robot_lab.py [--download-speech-model | --web-only]"
        )
    else:
        ui_loop()
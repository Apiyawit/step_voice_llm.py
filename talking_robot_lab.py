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

from dhamma_db import (
    get_playlist_by_category,
    get_teaching_by_key,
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

# Optional GPIO pin configuration via environment variables
MOUTH_SERVO_PIN = os.getenv("MOUTH_SERVO_PIN")  # e.g., "18"
STATUS_LED_PIN = os.getenv("STATUS_LED_PIN")    # e.g., "23"

LANGUAGES = {
    "th": {
        "name": "Thai",
        "voice": "th-TH-NiwatNeural",
        "tts_rate": "-20%",
        "recognition": "th-TH",
        "system_prompt": (
            "คุณคือหุ่นยนต์เทศนาและผู้สอนธรรมะ ตอบคำถามเป็นภาษาไทยที่สุภาพ "
            "อบอุ่น กระชับ เข้าใจง่าย ตอบตรงคำถามที่ถูกถามเท่านั้น "
            "ห้ามเกริ่นก่อนตอบ ห้ามเริ่มด้วยสวัสดี ทักทายหรือคำชื่นชม "
            "ห้ามถามย้อนกลับ ห้ามสรุปยาว ห้ามใส่ตัวอย่างที่ไม่ได้ขอ "
            "ตอบให้สั้นที่สุดที่ครบและชัดเจน แต่ไม่เกิน 2 ประโยค ห้ามใช้สัญลักษณ์พิเศษ "
            "หากคำถามได้รับการถอดเสียงอาจมีการสะกดผิด ให้ใช้บริบทและคำที่ใกล้เคียง "
            "เพื่อแก้ความหมายให้ถูกต้อง แต่ห้ามเดาข้อมูลที่ไม่มีหลักฐาน หากไม่แน่ใจให้ถามซ้ำ "
            "โดยเฉพาะคำธรรมะและพจนานุกรมทางพระพุทธศาสนาต้องสะกดให้ถูก เช่น ศีล 5 สังขาร อริยสัจ "
            "หากถามถึงรายการหลักธรรมที่มีจำนวนแน่นอน ต้องแจกแจงเป็นข้อและตอบให้ครบทุกข้อ "
        ),
        "greeting": "เจริญพรครับ วันนี้ขอชวนมาฟังธรรมะสั้น ๆ เพื่อตั้งสติและผ่อนคลายจิตใจกันครับ",
        "project_summary": (
            "หลักธรรมสำคัญที่นำมาฝากกัน คือ สติ ความกตัญญู และความเมตตา "
            "หนึ่ง มีสติรู้ตัวอยู่กับปัจจุบัน ลมหายใจเข้าออก และสิ่งที่กำลังทำ "
            "สอง รู้จักกตัญญูกตเวทีต่อผู้มีพระคุณและสิ่งดีงามรอบตัว "
            "สาม มีเมตตาและให้อภัย ลดความโกรธและความยึดมั่นในใจ "
            "และสี่ พากเพียรทำกุศล ละเว้นความชั่ว และทำจิตใจให้ผ่องใสครับ"
        ),
        "eightfold_path": (
            "มรรค 8 หรืออริยมรรคมีองค์แปด ประกอบด้วย "
            "1. สัมมาทิฏฐิ 2. สัมมาสังกัปปะ 3. สัมมาวาจา 4. สัมมากัมมันตะ "
            "5. สัมมาอาชีวะ 6. สัมมาวายามะ 7. สัมมาสติ และ 8. สัมมาสมาธิครับ"
        ),
        "iddhipada_four": (
            "อิทธิบาท 4 คือหลักธรรมแห่งความสำเร็จ ประกอบด้วย "
            "1. ฉันทะ คือความพอใจในสิ่งที่ทำ 2. วิริยะ คือความเพียร "
            "3. จิตตะ คือความตั้งใจเอาใจใส่ และ 4. วิมังสา คือการไตร่ตรองตรวจสอบครับ"
        ),
        "teaching_guide_1": (
            "บทสอนธรรมะชุดที่หนึ่ง สติและความสงบในชีวิตประจำวัน "
            "เน้นการรู้ลมหายใจเข้าออก การตั้งสติเมื่อใจฟุ้งซ่าน "
            "การไม่ไหลตามอารมณ์โกรธหรือกังวล และการกลับมาอยู่กับปัจจุบันครับ"
        ),
        "teaching_guide_2": (
            "บทสอนธรรมะชุดที่สอง การปล่อยวาง ความเมตตา และทางสายกลาง "
            "เน้นการยอมรับสิ่งที่ผ่านไปแล้ว การแผ่เมตตาและให้อภัย "
            "การเดินสายกลางไม่ตึงหรือหย่อนเกินไป และการหมั่นทำความดีให้สม่ำเสมอครับ"
        ),
        "teaching_guide_3": (
            "บทสอนธรรมะชุดที่สาม ความกตัญญู ขันติ และอิทธิบาทสี่ "
            "เน้นการระลึกถึงพระคุณของผู้มีอุปการะคุณ การอดทนอดกลั้นต่อคำพูดและการกระทำ "
            "การมีความพอใจรักในสิ่งที่ดีงาม มีความเพียรพยายาม ตั้งใจจริง และหมั่นพิจารณาหาเหตุผลครับ"
        ),
        "teaching_guide_4": (
            "บทสอนธรรมะชุดที่สี่ การเข้าใจความทุกข์ หนทางดับทุกข์ และใจที่ผ่องใส "
            "เน้นการรู้จักสาเหตุของความทุกข์คือความอยากและความยึดมั่น "
            "การฝึกตนให้มีศีล สมาธิ และปัญญา เพื่อคลายความเร่าร้อนในใจ "
            "และการละเว้นความชั่ว ทำความดี และทำจิตใจให้บริสุทธิ์ผ่องใสครับ"
        ),
        "exit_phrases": ("หยุด", "เลิก", "ปิดระบบ"),
        "shutdown": "ปิดระบบหุ่นยนต์พูดคุยแล้วครับ สวัสดีครับ",
        "llm_error": "ขออภัยครับ ตอนนี้ติดต่อโมเดลภาษาไม่ได้ กรุณาตรวจสอบระบบโอลลามาครับ",
    },
    "en": {
        "name": "English",
        "voice": "en-US-GuyNeural",
        "tts_rate": "-20%",
        "recognition": "en-US",
        "system_prompt": (
            "You are a warm Dhamma teacher. Answer clearly in natural English "
            "and directly address the question. Do not use a greeting or preamble, "
            "repeat the question, add unrelated examples, or ask a follow-up. "
            "Keep the answer as short as possible and use no more than two sentences."
        ),
        "greeting": "Greetings. Today I invite you to listen to brief Dhamma reflections to cultivate mindfulness and relax the mind.",
        "project_summary": (
            "Key Dhamma principles to share today are mindfulness, gratitude, and loving kindness. "
            "One, stay mindful in the present moment, aware of the breath and whatever you are doing. "
            "Two, cultivate gratitude toward those who have helped you and the good things around you. "
            "Three, practice loving kindness and forgiveness to ease anger and attachment in the mind. "
            "And four, strive to do wholesome deeds, avoid unwholesome actions, and keep the mind pure and clear."
        ),
        "eightfold_path": (
            "The Noble Eightfold Path consists of 1. Right View, 2. Right Intention, "
            "3. Right Speech, 4. Right Action, 5. Right Livelihood, 6. Right Effort, "
            "7. Right Mindfulness, and 8. Right Concentration."
        ),
        "iddhipada_four": (
            "The four bases of accomplishment are 1. Chanda (desire), 2. Viriya (effort), "
            "3. Citta (focused intention), and 4. Vimamsa (investigation)."
        ),
        "teaching_guide_1": (
            "Dhamma teaching set one covers mindfulness and peace in daily life. "
            "It focuses on awareness of breathing in and out, grounding the mind when distracted, "
            "not being swept away by anger or worry, and returning to the present moment."
        ),
        "teaching_guide_2": (
            "Dhamma teaching set two covers letting go, loving kindness, and the middle way. "
            "It focuses on accepting what has passed, radiating loving kindness and forgiveness, "
            "walking the middle way without being too tense or too lax, and practicing goodness steadily."
        ),
        "teaching_guide_3": (
            "Dhamma teaching set three covers gratitude, patience, and the four bases of accomplishment. "
            "It focuses on remembering the kindness of benefactors, enduring harsh words and actions with patience, "
            "and nurturing wholesome desire, perseverance, wholehearted intention, and careful investigation."
        ),
        "teaching_guide_4": (
            "Dhamma teaching set four covers understanding suffering, the path to ending suffering, and a bright mind. "
            "It focuses on recognizing craving and attachment as roots of suffering, "
            "cultivating virtue, concentration, and wisdom to calm inner heat, "
            "and avoiding evil, doing good, and purifying the mind."
        ),
        "exit_phrases": ("stop", "exit", "shutdown"),
        "shutdown": "Shutting down the talking robot. Goodbye.",
        "llm_error": "Sorry, I cannot reach the language model right now. Please check Ollama.",
    },
}

shared = {
    "speaking": False,
    "status": "พร้อมใช้งาน",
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
                    "คำพูดภาษาไทยเกี่ยวกับพระพุทธศาสนาและธรรมะ "
                    "คำสำคัญ: ศีล 5, ศีล, สังขาร, อริยสัจ, ปฏิจจสมุปบาท, ทุกข์, "
                    "สมาธิ, ปัญญา, เมตตา, กตัญญู, ขันติ, อิทธิบาท, นิโรธ, "
                    "อริยบุคคล, มรรค, ไตรสิกขา"
                    if language_code == "th"
                    else "English speech about Buddhism and Dhamma."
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
            shared["status"] = "กำลังฟัง..."
            recognizer.adjust_for_ambient_noise(source, duration=0.4)
            audio = recognizer.listen(source, timeout=1, phrase_time_limit=10)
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
    shared["status"] = "กำลังคิดคำตอบ..."
    print("[LLM] กำลังคิดคำตอบ...")
    cleaned_prompt = (
        normalize_thai_transcript(prompt_text) if language_code == "th" else prompt_text.strip()
    )
    language = LANGUAGES[language_code]
    normalized = cleaned_prompt.casefold()

    db_hit = search_dhamma(cleaned_prompt, language_code)
    if db_hit is not None:
        topic_key, content = db_hit
        return content, topic_key, f"db:{topic_key}"

    if any(word in normalized for word in ("สิ่งที่ต้องได้", "โปรเจค", "คู่มือ", "deliverable", "project")):
        topic_key = "project_summary"
        return get_teaching_text(topic_key, language_code), topic_key, f"db:{topic_key}"
    if any(word in normalized for word in ("สอนชุดที่ 1", "พื้นฐานเสียง", "guide 1", "step 1")):
        topic_key = "teaching_guide_1"
        return get_teaching_text(topic_key, language_code), topic_key, f"db:{topic_key}"
    if any(word in normalized for word in ("สอนชุดที่ 2", "เต็มรูปแบบ", "guide 2", "step 2")):
        topic_key = "teaching_guide_2"
        return get_teaching_text(topic_key, language_code), topic_key, f"db:{topic_key}"

    if expected_revision != shared["language_revision"]:
        return "", None, MODEL_NAME

    cache_key = f"{language_code}:{normalized}"
    cached_answer = answer_cache.get(cache_key)
    if cached_answer:
        return cached_answer, None, MODEL_NAME

    try:
        messages = [{"role": "system", "content": language["system_prompt"]}]
        if shared["conversation_language_revision"] == expected_revision:
            messages.extend(shared["conversation_history"][-2:])
        messages.append({"role": "user", "content": cleaned_prompt})
        res = ollama.chat(
            model=MODEL_NAME,
            messages=messages,
            think=False,
            keep_alive="30m",
            options={"num_predict": 256, "temperature": 0.1, "top_p": 0.85},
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
    rate: str = "-20%",
):
    tts = edge_tts.Communicate(
        text,
        voice_name,
        rate=rate,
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
    language = LANGUAGES[language_code or shared["language"]]
    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as audio_file:
        audio_path = audio_file.name

    try:
        try:
            speech_timing = asyncio.run(
                save_tts(
                    text,
                    language["voice"],
                    audio_path,
                    language["tts_rate"],
                )
            )
        except (aiohttp.ClientError, EdgeTTSException, httpx.HTTPError, OSError) as error:
            print(f"[TTS] Could not generate speech: {error}")
            shared["status"] = "พร้อมรับคำถาม"
            return
        if expected_revision != shared["language_revision"] or not shared["running"]:
            return
        with audio_lock:
            if expected_revision != shared["language_revision"] or not shared["running"]:
                return
            if not pygame.mixer.get_init():
                pygame.mixer.init()
            shared["status"] = "กำลังพูด..."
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
                    shared["status"] = "พร้อมฟัง..."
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
    playlist = get_playlist_by_category(language_code, ("overview", "teaching_guide"), limit=3)
    if not playlist:
        language = LANGUAGES[language_code]
        playlist = [
            language[key]
            for key in ("project_summary", "teaching_guide_1", "teaching_guide_2")
            if language.get(key)
        ]
    for text in playlist:
        if not text or revision != shared["language_revision"] or not shared["running"]:
            break
        shared["last_answer"] = text
        speak(text, language_code, revision)


def announce_language(revision: int):
    language_code = shared["language"]
    try:
        if language_code == "th" and revision == shared["language_revision"]:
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
            shared["status"] = "พร้อมฟัง..."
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

    # Fallback wave animation if WordBoundary metadata is unavailable
    now = pygame.time.get_ticks() / 1000.0
    return abs(math.sin(now * 14.0)) * 0.75 + abs(math.sin(now * 7.0)) * 0.25


REMOTE_CHAT_PAGE = """<!doctype html>
<html lang="th">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>หุ่นยนต์สอนธรรมะ</title>
<style>
* { box-sizing: border-box; }
body { font: 20px sans-serif; width: min(960px, calc(100% - 32px)); margin: 1rem auto; background: #12161e; color: #f1f5f9; }
h1 { margin: 0 0 1.4rem; font-size: clamp(2rem, 4vw, 2.8rem); line-height: 1.3; }
label { display: block; margin-bottom: .5rem; font-weight: 600; }
textarea, select { width: 100%; padding: .8rem; border-radius: 9px; border: 1px solid #334155; background: #1e293b; color: #f8fafc; font: inherit; }
select { height: 58px; }
textarea { min-height: 156px; resize: vertical; }
button { margin-top: 1rem; padding: 1rem 1.4rem; border-radius: 8px; border: none; background: #38bdf8; color: #0f172a; font: inherit; font-weight: bold; cursor: pointer; }
button:disabled { opacity: 0.6; cursor: not-allowed; }
.card { display: flex; align-items: center; min-height: 126px; background: #1e293b; padding: 1.25rem; border-radius: 12px; margin-top: 1.25rem; }
#status { margin: 0; overflow-wrap: anywhere; white-space: pre-wrap; line-height: 1.5; }
@media (max-width: 600px) {
  body { font-size: 18px; }
  h1 { font-size: 2rem; }
}
</style>
</head>
<body>
<h1>หุ่นยนต์สอนธรรมะ</h1>
<form id="ask-form">
<label id="speech-language-label" for="speech-language">ภาษาที่ใช้พูด</label>
<select id="speech-language">
<option value="th-TH">ไทย</option>
<option value="en-US">English</option>
</select>
<button id="voice" type="button">เริ่มสนทนาด้วยเสียง</button>
<textarea id="question" maxlength="1000" required placeholder="พิมพ์หรือพูดคำถามเกี่ยวกับธรรมะ..."></textarea>
<button id="submit" type="submit">ส่งคำถาม</button>
</form>
<div class="card">
<p id="status" role="status">พร้อมตอบคำถามเรื่องธรรมะ</p>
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
status.addEventListener("wheel", (event) => {
  const maxScrollLeft = status.scrollWidth - status.clientWidth;
  if (maxScrollLeft <= 0 || Math.abs(event.deltaY) <= Math.abs(event.deltaX)) return;
  const nextScrollLeft = Math.max(0, Math.min(maxScrollLeft, status.scrollLeft + event.deltaY));
  if (nextScrollLeft !== status.scrollLeft) {
    status.scrollLeft = nextScrollLeft;
    event.preventDefault();
  }
}, { passive: false });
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
    ? "Dhamma Teaching Robot"
    : "หุ่นยนต์สอนธรรมะ";
  document.documentElement.lang = isEnglish ? "en" : "th";
  document.title = title;
  pageHeading.textContent = title;
  speechLanguageLabel.textContent = isEnglish ? "Language" : "ภาษาที่ใช้พูด";
  question.placeholder = isEnglish ? "Type or ask about Dhamma..." : "พิมพ์หรือพูดคำถามเกี่ยวกับธรรมะ...";
  button.textContent = isEnglish ? "Submit a question" : "ส่งคำถาม";
  if (status.textContent === "พร้อมตอบคำถามเรื่องธรรมะ" || status.textContent === "Ready to answer Dhamma questions") {
    status.textContent = isEnglish ? "Ready to answer Dhamma questions" : "พร้อมตอบคำถามเรื่องธรรมะ";
  }
  updateVoiceButton();
}

speechLanguage.addEventListener("change", updatePageTitle);

function updateVoiceButton() {
  const isEnglish = speechLanguage.value === "en-US";
  if (mediaRecorder && mediaRecorder.state === "recording") {
    voiceButton.textContent = isEnglish ? "Stop and send question" : "หยุดพูดและส่งคำถาม";
  } else {
    voiceButton.textContent = voiceConversation
      ? isEnglish ? "Stop voice conversation" : "หยุดสนทนาด้วยเสียง"
      : isEnglish ? "Start a voice conversation" : "เริ่มสนทนาด้วยเสียง";
  }
}

async function startServerMicrophone(languageCode) {
  status.textContent = "กำลังฟังจากไมโครโฟนของเครื่อง... พูดคำถามแล้วรอประมวล";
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
      status.textContent = "บันทึกเสียงไม่สำเร็จ สามารถพิมพ์คำถามแทนได้";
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
        status.textContent = "ไม่พบเสียงที่บันทึก สามารถลองพูดอีกครั้งหรือพิมพ์คำถามได้";
        if (voiceConversation) window.setTimeout(startRecording, 300);
        return;
      }
      void processQuestion("", audio, language);
    };

    recorder.start();
    status.textContent = "กำลังฟัง... พูดคำถามแล้วกดปุ่มเพื่อส่ง (ไม่เกิน 15 วินาที)";
    recordingTimer = window.setTimeout(() => {
      if (recorder.state === "recording") {
        status.textContent = "ครบ 15 วินาที กำลังส่งเสียงไปถอดความ...";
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
    const detail = error && error.name ? ` (${error.name})` : "";
    if (error && error.name === "NotAllowedError") {
      status.textContent = "เบราว์เซอร์ปฏิเสธสิทธิ์ไมโครโฟน โปรดกด Allow และอนุญาต localhost ในตั้งค่าไมโครโฟนของเบราว์เซอร์" + detail;
    } else if (error && error.name === "NotFoundError") {
      const languageCode = speechLanguage.value === "en-US" ? "en" : "th";
      voiceConversation = false;
      await startServerMicrophone(languageCode);
      return;
    } else if (error && error.name === "NotReadableError") {
      status.textContent = "ไมโครโฟนถูกใช้งานอยู่หรือเบราว์เซอร์เข้าถึงไม่ได้ โปรดปิดโปรแกรมอัดเสียงแล้วลองอีกครั้ง" + detail;
    } else {
      status.textContent = "เปิดไมโครโฟนไม่สำเร็จ โปรดอนุญาตการใช้ไมโครโฟนแล้วลองอีกครั้ง" + detail;
    }
    updateVoiceButton();
  } finally {
    recordingStarting = false;
  }
}

if (!supportsAudioRecording) {
  voiceButton.disabled = true;
  status.textContent = "เบราว์เซอร์ไม่รองรับการบันทึกเสียง สามารถพิมพ์คำถามได้";
} else {
  voiceButton.addEventListener("click", () => {
    if (mediaRecorder && mediaRecorder.state === "recording") {
      status.textContent = "กำลังส่งเสียงไปถอดความ...";
      mediaRecorder.stop();
      return;
    }
    if (voiceConversation) {
      voiceConversation = false;
      status.textContent = requestPending ? "จะหยุดฟังหลังจบคำตอบนี้" : "หยุดสนทนาด้วยเสียงแล้ว";
    } else {
      voiceConversation = true;
      status.textContent = "กำลังเริ่มบันทึกเสียง...";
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
      status.textContent = "กำลังถอดเสียงแบบออฟไลน์...";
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
    if (!questionText) throw new Error("กรุณาพูดหรือพิมพ์คำถาม");

    status.textContent = "กำลังคิดคำตอบ...";
    const response = await fetch("/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question: questionText })
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.message || "ส่งคำถามไม่สำเร็จ");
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
        self._send_json(200, f"หุ่นยนต์ตอบแล้ว: {shared['last_answer']}")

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
    print(f"Remote Q&A listening on port {port} -> http://<robot-ip>:{port}")
    return server


def run_web_only():
    configure_console_output()
    init_audio_runtime()
    server = create_remote_chat_server()
    port = server.server_address[1]
    print(f"Remote Q&A listening on port {port} -> http://<robot-ip>:{port}")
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
        ("หุ่นยนต์สอนธรรมะ - คู่มือและคีย์ลัด", font_title, (125, 211, 252)),
        ("1. Pipeline: ไมโครโฟน (STT) -> DB/Ollama LLM -> Edge-TTS -> จอ/Servo", font_body, (241, 245, 249)),
        (f"2. โมเดลปัจจุบัน: {MODEL_NAME} | ภาษา: {LANGUAGES[shared['language']]['name']}", font_body, (241, 245, 249)),
        ("3. คีย์ลัด: [T] ภาษาไทย | [E] English | [G] ดู/ฟังสรุป | [H] คู่มือ", font_body, (253, 224, 71)),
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
    title = "สรุปธรรมะ (กด G เพื่อปิด)" if language_code == "th" else "Dhamma Summary (press G to close)"
    title_surface = font_title.render(title, True, (125, 211, 252))
    screen.blit(title_surface, (55, 55))

    summary = get_teaching_text("project_summary", language_code) or LANGUAGES[language_code]["project_summary"]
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
    pygame.display.set_caption("หุ่นยนต์สอนธรรมะ - T: ไทย | E: English | G: ธรรมะ | H: ช่วยเหลือ")
    clock = pygame.time.Clock()
    font_title = get_thai_font(26)
    font_body = get_thai_font(20)
    font_summary = get_thai_font(24)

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
                                "Dhamma Teaching Robot - T: Thai | E: English | G: Dhamma | H: Help"
                            )
                        else:
                            lang_name = LANGUAGES[selected_language]["name"]
                            pygame.display.set_caption(
                                f"หุ่นยนต์สอนธรรมะ - {lang_name} (T: ไทย | E: English | G: ธรรมะ | H: ช่วยเหลือ)"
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

        # Status bar at bottom
        status_text = f"[{LANGUAGES[shared['language']]['name']}] {shared['status']}   |   H: คู่มือ / G: สรุป"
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
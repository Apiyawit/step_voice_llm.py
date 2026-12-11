import asyncio
import io
import ipaddress
import json
import math
import os
import platform
import random
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Protocol, cast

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

ROBOT_MODE = os.getenv("ROBOT_MODE", "auto").strip().lower()  # "auto" | "online" | "offline"
ASR_MODEL_NAME = os.getenv("ROBOT_ASR_MODEL", "medium")
_asr_model = None
_asr_lock = threading.Lock()


def has_internet(timeout: float = 0.8) -> bool:
    if ROBOT_MODE == "offline":
        return False
    if ROBOT_MODE == "online":
        return True
    for host in ("8.8.8.8", "1.1.1.1"):
        try:
            with socket.create_connection((host, 53), timeout=timeout):
                return True
        except OSError:
            continue
    return False


def transcribe_offline_wav(wav_bytes: bytes, language_code: str) -> str:
    global _asr_model
    os.environ["HF_HUB_OFFLINE"] = "1"
    from faster_whisper import WhisperModel

    with _asr_lock:
        if _asr_model is None:
            _asr_model = WhisperModel(
                ASR_MODEL_NAME,
                device="cpu",
                compute_type="int8",
                cpu_threads=max(1, (os.cpu_count() or 2) // 2),
            )
        segments, _ = _asr_model.transcribe(
            io.BytesIO(wav_bytes),
            language=language_code,
            beam_size=5,
            vad_filter=True,
            condition_on_previous_text=False,
        )
        transcript = " ".join(seg.text.strip() for seg in segments).strip()
    if transcript and language_code == "th":
        transcript = normalize_thai_transcript(transcript)
    return transcript


def estimate_wav_timing(wav_path: str, text: str):
    try:
        with wave.open(wav_path, "rb") as wf:
            frames = wf.getnframes()
            rate = wf.getframerate() or 16000
            total_ms = int((frames / rate) * 1000)
    except Exception:
        total_ms = max(800, len(text) * 90)
    words = [w for w in text.split() if w] or [text]
    step_ms = max(120, total_ms // max(1, len(words)))
    timings = []
    cur = 0
    for w in words:
        dur = min(step_ms, max(80, total_ms - cur))
        if dur <= 0:
            break
        timings.append((cur, dur, w))
        cur += dur
    return timings


def synthesize_offline_wav(text: str, wav_path: str, language_code: str) -> bool:
    piper_bin = shutil.which("piper")
    piper_model = (
        os.getenv("PIPER_MODEL_TH")
        if language_code == "th"
        else os.getenv("PIPER_MODEL_EN")
    ) or os.getenv("PIPER_MODEL_PATH")
    if piper_bin and piper_model and os.path.exists(piper_model):
        proc = subprocess.run(
            [piper_bin, "--model", piper_model, "--output_file", wav_path],
            input=text.encode("utf-8"),
            capture_output=True,
            check=False,
        )
        if proc.returncode == 0 and os.path.exists(wav_path) and os.path.getsize(wav_path) > 44:
            return True

    espeak_bin = shutil.which("espeak-ng") or shutil.which("espeak")
    if espeak_bin:
        voice = "th" if language_code == "th" else "en"
        proc = subprocess.run(
            [espeak_bin, "-v", voice, "-s", "145", "-w", wav_path, text],
            capture_output=True,
            check=False,
        )
        if proc.returncode == 0 and os.path.exists(wav_path) and os.path.getsize(wav_path) > 44:
            return True

    try:
        import pyttsx3

        engine = pyttsx3.init()
        engine.setProperty("rate", 145)
        engine.save_to_file(text, wav_path)
        engine.runAndWait()
        if os.path.exists(wav_path) and os.path.getsize(wav_path) > 44:
            return True
    except Exception:
        pass
    return False


init_db()

DEFAULT_MODEL = (
    "qwen2.5:1.5b"
    if platform.machine().lower().startswith(("arm", "aarch"))
    else "qwen3.5:4b"
)
MODEL_NAME = os.getenv("OLLAMA_MODEL", DEFAULT_MODEL)
LANGUAGES = {
    "th": {
        "name": "Thai",
        "voice": "th-TH-NiwatNeural",
        "tts_rate": "-20%",
        "recognition": "th-TH",
        "system_prompt": (
            "คุณคือหุ่นยนต์เทศนาและผู้สอนธรรมะ ตอบคำถามเป็นภาษาไทยที่สุภาพ "
            "อบอุ่น กระชับ เข้าใจง่าย ความยาวไม่เกิน 2 ประโยค และห้ามใช้สัญลักษณ์พิเศษ"
        ),
        "greeting": "เจริญพรครับ วันนี้ขอชวนมาฟังธรรมะสั้น ๆ เพื่อตั้งสติและผ่อนคลายจิตใจกันครับ",
        "project_summary": (
            "หลักธรรมสำคัญที่นำมาฝากกัน คือ สติ ความกตัญญู และความเมตตา "
            "หนึ่ง มีสติรู้ตัวอยู่กับปัจจุบัน ลมหายใจเข้าออก และสิ่งที่กำลังทำ "
            "สอง รู้จักกตัญญูกตเวทีต่อผู้มีพระคุณและสิ่งดีงามรอบตัว "
            "สาม มีเมตตาและให้อภัย ลดความโกรธและความยึดมั่นในใจ "
            "และสี่ พากเพียรทำกุศล ละเว้นความชั่ว และทำจิตใจให้ผ่องใสครับ"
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
        "shutdown": "ปิดโปรแกรมแล้วครับ สวัสดีครับ",
    },
    "en": {
        "name": "English",
        "voice": "en-US-GuyNeural",
        "tts_rate": "-20%",
        "recognition": "en-US",
        "system_prompt": (
            "You are a warm Dhamma teacher. Answer clearly in natural English "
            "in no more than two sentences, without special symbols."
        ),
        "greeting": "Greetings. Today I invite you to listen to brief Dhamma reflections to cultivate mindfulness and relax the mind.",
        "project_summary": (
            "Key Dhamma principles to share today are mindfulness, gratitude, and loving kindness. "
            "One, stay mindful in the present moment, aware of the breath and whatever you are doing. "
            "Two, cultivate gratitude toward those who have helped you and the good things around you. "
            "Three, practice loving kindness and forgiveness to ease anger and attachment in the mind. "
            "And four, strive to do wholesome deeds, avoid unwholesome actions, and keep the mind pure and clear."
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
        "shutdown": "Shutting down. Goodbye.",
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
}
audio_lock = threading.Lock()
announcement_condition = threading.Condition()
remote_question_lock = threading.Lock()


class _GoogleSpeechRecognizer(Protocol):
    def recognize_google(self, audio_data: sr.AudioData, language: str = "en-US") -> str: ...


def get_teaching_text(topic_key: str, language_code: str) -> str:
    db_text = get_teaching_by_key(topic_key, lang=language_code)
    if db_text:
        return db_text
    return LANGUAGES[language_code].get(topic_key, "")


def microphone_source():
    device_index = os.getenv("MICROPHONE_DEVICE_INDEX")
    if device_index is None:
        return sr.Microphone()
    try:
        return sr.Microphone(device_index=int(device_index))
    except ValueError as error:
        raise ValueError("MICROPHONE_DEVICE_INDEX must be an integer") from error


def listen():
    recognizer = sr.Recognizer()
    language_code = shared["language"]
    language_revision = shared["language_revision"]
    language = LANGUAGES[language_code]
    with microphone_source() as source:
        shared["status"] = "กำลังฟัง..."
        print(f"\nListening in {language['name']}...")
        recognizer.adjust_for_ambient_noise(source, duration=0.5)
        try:
            audio = recognizer.listen(source, timeout=1, phrase_time_limit=10)
            shared["status"] = "กำลังแปลงเสียง..."
            text = ""
            if has_internet():
                try:
                    google_recognizer = cast(_GoogleSpeechRecognizer, recognizer)
                    text = google_recognizer.recognize_google(
                        audio,
                        language=language["recognition"],
                    )
                    if text and language_code == "th":
                        text = normalize_thai_transcript(text)
                except Exception:
                    text = transcribe_offline_wav(audio.get_wav_data(), language_code)
            else:
                text = transcribe_offline_wav(audio.get_wav_data(), language_code)
            if not text:
                return None, language_code, language_revision
            print(f"คุณ: {text}")
            return text, language_code, language_revision
        except sr.WaitTimeoutError:
            return None, language_code, language_revision
        except sr.UnknownValueError:
            print("ไม่เข้าใจเสียงที่พูด")
            return None, language_code, language_revision
        except sr.RequestError as error:
            print(f"บริการแปลงเสียงไม่พร้อมใช้งาน: {error}")
            return None, language_code, language_revision


def answer_question(prompt_text: str, language_code: str, source: str) -> str:
    print("กำลังคิดคำตอบ...")
    cleaned_question = (
        normalize_thai_transcript(prompt_text) if language_code == "th" else prompt_text.strip()
    )
    language = LANGUAGES[language_code]

    db_hit = search_dhamma(cleaned_question, language_code)
    if db_hit is not None:
        topic_key, answer = db_hit
        log_dhamma_interaction(
            source=source,
            lang=language_code,
            model=f"db:{topic_key}",
            question=cleaned_question,
            answer=answer,
            matched_topic=topic_key,
        )
        print(f"หุ่นยนต์ (DB:{topic_key}): {answer}")
        return answer

    res = ollama.chat(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": language["system_prompt"]},
            {"role": "user", "content": cleaned_question},
        ],
        think=False,
        options={"num_predict": 128},
    )
    answer = res["message"]["content"].replace("*", "").replace("#", "").strip()
    log_dhamma_interaction(
        source=source,
        lang=language_code,
        model=MODEL_NAME,
        question=cleaned_question,
        answer=answer,
        matched_topic=None,
    )
    print(f"หุ่นยนต์: {answer}")
    return answer


def ask_llm(prompt_text: str, language_code: str, source: str = "microphone") -> str:
    return answer_question(prompt_text, language_code, source=source)


async def save_tts(text, voice_name, audio_path, rate="-20%"):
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


def speak(text, language_code=None, expected_revision=None):
    if expected_revision is None:
        expected_revision = shared["language_revision"]
    lang_code = language_code or shared["language"]
    language = LANGUAGES[lang_code]
    online_ready = has_internet()
    suffix = ".mp3" if online_ready else ".wav"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as audio_file:
        audio_path = audio_file.name

    try:
        speech_timing = []
        used_offline = False
        if online_ready:
            try:
                speech_timing = asyncio.run(
                    save_tts(
                        text,
                        language["voice"],
                        audio_path,
                        language["tts_rate"],
                    )
                )
            except Exception:
                used_offline = True
        else:
            used_offline = True

        if used_offline:
            if os.path.exists(audio_path):
                os.remove(audio_path)
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as wav_file:
                audio_path = wav_file.name
            if not synthesize_offline_wav(text, audio_path, lang_code):
                print("[TTS] ไม่พบโปรแกรม TTS ออฟไลน์ (ติดตั้ง piper หรือ espeak-ng)")
                shared["status"] = "พร้อมฟัง..."
                return
            speech_timing = estimate_wav_timing(audio_path, text)
        if expected_revision != shared["language_revision"]:
            return
        with audio_lock:
            if expected_revision != shared["language_revision"]:
                return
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
                    time.sleep(0.05)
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


def process_remote_question(question):
    with remote_question_lock:
        language_code = shared["language"]
        revision = shared["language_revision"]
        answer = ask_llm(question, language_code, source="web_remote")
        if revision != shared["language_revision"]:
            return False
        speak(answer, language_code, revision)
        return revision == shared["language_revision"]


def speak_project_material(language_code, revision):
    playlist = get_playlist_by_category(language_code, ("overview", "teaching_guide"))
    if not playlist:
        language = LANGUAGES[language_code]
        playlist = [
            language[key]
            for key in ("project_summary", "teaching_guide_1", "teaching_guide_2", "teaching_guide_3", "teaching_guide_4")
            if language.get(key)
        ]
    for text in playlist:
        if revision != shared["language_revision"]:
            break
        speak(text, language_code, revision)


def announce_language(language_code, revision):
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
        speak(greeting, active_language, active_revision)
        if shared["language_revision"] == active_revision:
            speak_project_material(active_language, active_revision)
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
                announce_language(active_language, active_revision)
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
            active_language = shared["language"]
            active_revision = shared["language_revision"]
            if shared["announced_revision"] != active_revision:
                shared["announced_revision"] = active_revision
                announce_language(active_language, active_revision)
            else:
                with announcement_condition:
                    while (
                        shared["running"]
                        and shared["language_revision"] == active_revision
                        and shared["announcement_completed_revision"] < active_revision
                    ):
                        announcement_condition.wait()
            continue
        if not question:
            continue

        language = LANGUAGES[active_language]
        if any(phrase in question.casefold() for phrase in language["exit_phrases"]):
            speak(language["shutdown"], active_language, active_revision)
            shared["running"] = False
            break
        answer = ask_llm(question, active_language, source="microphone")
        if shared["language_revision"] == active_revision:
            speak(answer, active_language, active_revision)


def language_from_key_event(event):
    scancode = getattr(event, "scancode", None)
    if event.key == pygame.K_t or scancode == pygame.KSCAN_T:
        return "th"
    if event.key == pygame.K_e or scancode == pygame.KSCAN_E:
        return "en"
    return None


def switch_language(language_code):
    if language_code == shared["language"]:
        return False
    shared["language"] = language_code
    shared["language_revision"] += 1
    revision = shared["language_revision"]
    shared["announced_revision"] = revision
    pygame.mixer.music.stop()
    threading.Thread(
        target=announce_language,
        args=(language_code, revision),
        daemon=True,
    ).start()
    return True


def mouth_open_at(position_ms):
    for start_ms, duration_ms, word in shared["speech_timing"]:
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


REMOTE_CHAT_PAGE = """<!doctype html>
<html lang="th">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>ถามหุ่นยนต์</title>
<style>
body { font: 16px sans-serif; max-width: 640px; margin: 3rem auto; padding: 0 1rem; }
textarea { box-sizing: border-box; width: 100%; min-height: 7rem; }
button { margin-top: .75rem; padding: .6rem 1rem; }
</style>
</head>
<body>
<h1>ถามหุ่นยนต์</h1>
<form id="ask-form">
<label for="speech-language">ภาษาที่ใช้พูด</label>
<select id="speech-language">
<option value="th-TH">ไทย</option>
<option value="en-US">English</option>
</select>
<button id="voice" type="button">เริ่มสนทนาด้วยเสียง</button>
<textarea id="question" maxlength="1000" required placeholder="พิมพ์หรือพูดคำถาม"></textarea>
<button id="submit" type="submit">ส่งคำถาม</button>
</form>
<p id="status" role="status">กดเริ่มสนทนาด้วยเสียงครั้งเดียว แล้วพูดถามต่อได้ หรือพิมพ์คำถาม</p>
<p>การถามด้วยเสียงใช้บริการแปลงเสียงของเบราว์เซอร์และต้องอนุญาตไมโครโฟน หากถูกบล็อกบนอุปกรณ์อื่น ให้ลองเปิด http://localhost:8765 บนเครื่องหุ่นยนต์ หรือใช้ไมค์บนแป้นพิมพ์</p>
<script>
const form = document.getElementById("ask-form");
const question = document.getElementById("question");
const button = document.getElementById("submit");
const voiceButton = document.getElementById("voice");
const speechLanguage = document.getElementById("speech-language");
const status = document.getElementById("status");
const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
let recognition = null;
let voiceConversation = false;
let recognitionActive = false;
let recognitionStarting = false;
let requestPending = false;

function updateVoiceButton() {
  voiceButton.textContent = voiceConversation ? "หยุดสนทนาด้วยเสียง" : "เริ่มสนทนาด้วยเสียง";
}

function startRecognition() {
  if (!recognition || !voiceConversation || requestPending || recognitionActive || recognitionStarting) return;
  recognition.lang = speechLanguage.value;
  recognitionStarting = true;
  try {
    recognition.start();
  } catch (error) {
    recognitionStarting = false;
    voiceConversation = false;
    status.textContent = "เริ่มไมโครโฟนไม่สำเร็จ โปรดอนุญาตไมโครโฟนแล้วลองอีกครั้ง";
    updateVoiceButton();
  }
}

if (!SpeechRecognition) {
  voiceButton.disabled = true;
  status.textContent = "เบราว์เซอร์ไม่รองรับการถามด้วยเสียง สามารถพิมพ์คำถามได้";
} else {
  recognition = new SpeechRecognition();
  recognition.continuous = false;
  recognition.interimResults = false;

  recognition.onstart = () => {
    recognitionStarting = false;
    recognitionActive = true;
    status.textContent = "กำลังฟัง...";
  };
  recognition.onresult = (event) => {
    question.value = event.results[0][0].transcript.trim();
    form.requestSubmit();
  };
  recognition.onerror = (event) => {
    const messages = {
      "not-allowed": "เบราว์เซอร์ไม่อนุญาตไมโครโฟน โปรดอนุญาตไมโครโฟนหรือเปิดหน้านี้ผ่าน HTTPS",
      "service-not-allowed": "บริการแปลงเสียงไม่พร้อมใช้งาน",
      "network": "บริการแปลงเสียงของเบราว์เซอร์เชื่อมต่อไม่ได้ ใช้ไมค์บนแป้นพิมพ์หรือพิมพ์คำถามแทน",
      "no-speech": "ไม่พบเสียงพูด กำลังฟังต่อ...",
      "audio-capture": "ไม่พบไมโครโฟน"
    };
    status.textContent = messages[event.error] || "แปลงเสียงไม่สำเร็จ ใช้ไมค์บนแป้นพิมพ์หรือพิมพ์คำถามแทน";
    if (event.error !== "no-speech" && !(event.error === "aborted" && requestPending)) {
      voiceConversation = false;
      updateVoiceButton();
    }
  };
  recognition.onend = () => {
    recognitionActive = false;
    recognitionStarting = false;
    if (voiceConversation && !requestPending) {
      window.setTimeout(startRecognition, 300);
    }
  };
  voiceButton.addEventListener("click", () => {
    if (voiceConversation) {
      voiceConversation = false;
      if (recognitionActive || recognitionStarting) recognition.stop();
      status.textContent = requestPending ? "จะหยุดฟังหลังจบคำตอบนี้" : "หยุดสนทนาด้วยเสียงแล้ว";
    } else {
      voiceConversation = true;
      status.textContent = "กำลังเริ่มสนทนาด้วยเสียง...";
      startRecognition();
    }
    updateVoiceButton();
  });
}
form.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (requestPending) return;
  requestPending = true;
  if (recognition && (recognitionActive || recognitionStarting)) recognition.stop();
  button.disabled = true;
  status.textContent = "กำลังคิดคำตอบ...";
  try {
    const response = await fetch("/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question: question.value })
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.message || "ส่งคำถามไม่สำเร็จ");
    status.textContent = result.message;
    form.reset();
  } catch (error) {
    status.textContent = error.message;
  } finally {
    button.disabled = false;
    requestPending = false;
    if (voiceConversation) window.setTimeout(startRecognition, 300);
  }
});
</script>
</body>
</html>"""


class RemoteChatHandler(BaseHTTPRequestHandler):
    def _is_lan_client(self):
        try:
            client_ip = ipaddress.ip_address(self.client_address[0])
            host = self.headers.get("Host", "").rsplit(":", 1)[0].strip("[]").lower()
            if host == "localhost":
                return client_ip.is_loopback
            return client_ip.is_private and ipaddress.ip_address(host).is_private
        except ValueError:
            return False

    def _send_json(self, status_code, message):
        body = json.dumps({"message": message}, ensure_ascii=False).encode("utf-8")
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
        if content_length <= 0:
            self._send_json(400, "Request body is required")
            return
        if content_length > 8192:
            self._send_json(413, "Request body must not exceed 8192 bytes")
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
        self._send_json(200, "หุ่นยนต์ตอบแล้ว")


class RemoteChatServer(ThreadingHTTPServer):
    daemon_threads = False


def start_remote_chat_server():
    port_value = os.getenv("ROBOT_CHAT_PORT", "8765")
    try:
        port = int(port_value)
    except ValueError as error:
        raise ValueError("ROBOT_CHAT_PORT must be an integer") from error
    if not 1 <= port <= 65535:
        raise ValueError("ROBOT_CHAT_PORT must be between 1 and 65535")
    server = RemoteChatServer(("0.0.0.0", port), RemoteChatHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(
        f"Remote Q&A listening on port {port}. "
        f"Open http://<robot-private-ip>:{port} from the same LAN."
    )
    return server


def ui_loop():
    pygame.init()
    if not pygame.mixer.get_init():
        pygame.mixer.init()
    screen = pygame.display.set_mode((800, 480))
    remote_server = start_remote_chat_server()
    pygame.display.set_caption("Step 1 Voice Assistant - T: Thai | E: English")
    clock = pygame.time.Clock()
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
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                shared["running"] = False
            elif event.type == pygame.KEYDOWN:
                selected_language = language_from_key_event(event)
                if selected_language and switch_language(selected_language):
                    pygame.display.set_caption(
                        f"Step 1 Voice Assistant - "
                        f"{LANGUAGES[selected_language]['name']} (T: Thai | E: English)"
                    )

        screen.fill((18, 22, 30))
        width, height = screen.get_size()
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

        eye_y = int(height * 0.36)
        left_x = int(width * 0.34)
        right_x = int(width * 0.66)
        radius = int(min(width, height) * 0.085)
        eye_height = max(4, int(2 * radius * eye_open))
        pygame.draw.ellipse(
            screen,
            (120, 210, 255),
            (left_x - radius, eye_y - eye_height // 2, 2 * radius, eye_height),
        )
        pygame.draw.ellipse(
            screen,
            (120, 210, 255),
            (right_x - radius, eye_y - eye_height // 2, 2 * radius, eye_height),
        )

        mouth_x = int(width * 0.50)
        mouth_y = int(height * 0.68)
        mouth_width = int(width * 0.16)
        if speaking:
            mouth_openness = mouth_open_at(pygame.mixer.music.get_pos())
            if mouth_openness > 0.08:
                mouth_height = max(4, int(height * 0.14 * mouth_openness))
                pygame.draw.ellipse(
                    screen,
                    (255, 190, 90),
                    (
                        mouth_x - mouth_width // 2,
                        mouth_y - mouth_height // 2,
                        mouth_width,
                        mouth_height,
                    ),
                )
            else:
                pygame.draw.arc(
                    screen,
                    (255, 190, 90),
                    (mouth_x - mouth_width // 2, mouth_y - 12, mouth_width, 24),
                    3.14,
                    6.28,
                    6,
                )
        else:
            pygame.draw.arc(
                screen,
                (255, 190, 90),
                (mouth_x - mouth_width // 2, mouth_y - 12, mouth_width, 24),
                3.14,
                6.28,
                6,
            )

        pygame.display.flip()
        clock.tick(30)

    shared["running"] = False
    remote_server.shutdown()
    remote_server.server_close()
    pygame.mixer.music.stop()
    pygame.quit()


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            reconfigure(errors="replace")
    ui_loop()
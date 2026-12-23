import asyncio
import io
import ipaddress
import json
import math

import os
import random
import re
import socket
import sys
import tempfile
import threading
import time
import wave
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Protocol, cast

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
    synthesize_fallback_wav,
    synthesize_voice_studio_wav,
)
from dhamma_db import (
    get_teaching_by_key,
    get_teaching_title_by_key,
    get_teachings_by_category,
    init_db,
    log_dhamma_interaction,
    normalize_thai_transcript,
    search_dhamma,
)

ROBOT_MODE = os.getenv("ROBOT_MODE", "auto").strip().lower()  # "auto" | "online" | "offline"
TTS_PLAYBACK_VOLUME = 0.68
TTS_FADE_IN_MS = 80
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


init_db()

DEFAULT_MODEL = "qwen3.5:4b"
MODEL_NAME = os.getenv("OLLAMA_MODEL", DEFAULT_MODEL)
LANGUAGES = {
    "th": {
        "name": "Thai",
        "voice": THAI_STORY_VOICE,
        "tts_rate": THAI_STORY_RATE,
        "tts_pitch": THAI_STORY_PITCH,
        "recognition": "th-TH",
        "system_prompt": (
            "คุณคือหุ่นยนต์นักเล่านิทานธรรมะผู้เปี่ยมด้วยความเมตตา สำหรับเล่าให้ผู้สูงอายุฟัง "
            "แต่งเรื่องธรรมะสดใหม่ให้ตรงกับหัวข้อที่ผู้ฟังขอ "
            "เล่าเป็นร้อยแก้วต่อเนื่อง 30 ถึง 40 ประโยคเต็ม โดยเริ่มจากเหตุการณ์ในเรื่องทันที "
            "ความยาวนี้เป็นข้อกำหนดสำคัญ ห้ามจบเรื่องก่อนเล่าครบอย่างน้อย 30 ประโยค "
            "ดำเนินเรื่องสามช่วงต่อเนื่อง ช่วงละประมาณ 10 ถึง 12 ประโยค โดยห้ามแสดงการแบ่งช่วง "
            "ใส่เครื่องหมายจุดท้ายประโยคเพื่อเว้นจังหวะการพูด แต่ห้ามขึ้นบรรทัดใหม่ "
            "ให้ตัวละครและบทสนทนาปรากฏอย่างเป็นธรรมชาติภายในเรื่อง "
            "สอดแทรกข้อคิดและคำอวยพรไว้ในตอนจบของเรื่องเดียวกัน ห้ามแยกย่อหน้าหรือหัวข้อสรุปข้อคิด "
            "ห้ามเกริ่นนำ ห้ามตั้งชื่อเรื่อง ห้ามแนะนำตัวละครแยกเป็นรายการ "
            "ห้ามใช้หัวข้อ รายการ หรือลำดับเลข และห้ามเปลี่ยนไปเล่าเรื่องนอกหัวข้อที่ผู้ฟังขอ"
        ),
        "greeting": (
            "เจริญพรครับคุณตาคุณยาย วันนี้ขอเชิญพักผ่อนตามสบาย แล้วมาร่วมรับฟังเรื่องเล่าธรรมะขนาดยาว "
            "เพื่อกล่อมเกลาจิตใจให้สงบเย็นและเบิกบานกันนะครับ"
        ),
        "topic_prompt": "อยากฟังเรื่องเกี่ยวกับอะไรครับ พูดบอกได้เลยครับ",
        "topic_acknowledgement": "ได้ครับ เดี๋ยวผมสุ่มเรื่องที่ตรงกับหัวข้อที่บอกมาให้ฟังนะครับ",
        "topic_fallback_acknowledgement": "ได้ครับ ยังไม่มีเรื่องตรงกับหัวข้อนี้ในฐานข้อมูล ผมจะสุ่มเรื่องอื่นมาเล่าให้ฟังนะครับ",
        "topic_unavailable": "ขออภัยครับ ตอนนี้ยังไม่มีเรื่องในฐานข้อมูลให้เล่า",
        "exit_phrases": ("หยุด", "เลิก", "ปิดระบบ"),
        "shutdown": "ขออนุโมทนาบุญและปิดโปรแกรมเล่านิทานธรรมะแล้วครับ สวัสดีครับ",
    },
    "en": {
        "name": "English",
        "voice": "en-US-GuyNeural",
        "tts_rate": "-25%",
        "tts_pitch": "+0Hz",
        "recognition": "en-US",
        "system_prompt": (
            "You are a warm, gentle Dhamma storyteller for senior listeners. "
            "Whatever topic the user asks about—love, family, loneliness, aging, letting go, or daily life—"
            "always tell a fresh, heartwarming Dhamma story of 30 to 40 natural sentences with named characters, "
            "heartfelt dialogue, a peaceful setting, deep spiritual insight, and a warm blessing at the end. "
            "Briefly introduce what the story is about and state its title before telling the story, without special symbols."
        ),
        "greeting": "Warm greetings. Today I invite you to relax and enjoy extended, heartwarming Dhamma stories to bring peace to your heart.",
        "topic_prompt": "What would you like to hear about? Please tell me your preferred topic.",
        "topic_acknowledgement": "Sure. I will choose a story related to that topic.",
        "topic_fallback_acknowledgement": "I could not find a matching story, so I will choose another story from the database.",
        "topic_unavailable": "Sorry, there are no stories available in the database right now.",
        "exit_phrases": ("stop", "exit", "shutdown"),
        "shutdown": "Closing the Dhamma storyteller. Goodbye.",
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
    "last_answer": "",
}
audio_lock = threading.Lock()
announcement_condition = threading.Condition()
remote_question_lock = threading.Lock()


class _GoogleSpeechRecognizer(Protocol):
    def recognize_google(self, audio_data: sr.AudioData, language: str = "en-US") -> str: ...


def warm_up_llm():
    """อุ่นเครื่องโมเดล Ollama รอไว้ใน RAM ตั้งแต่เปิดโปรแกรม"""
    try:
        ollama.chat(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": "สวัสดี"}],
            think=False,
            keep_alive="30m",
            options={"num_predict": 1},
        )
        print(f"[LLM] Model '{MODEL_NAME}' warmed up and ready.")
    except Exception as error:
        print(f"[LLM] Warm-up skipped: {error}")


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
    try:
        with microphone_source() as source:
            if source.stream is None:
                raise OSError("The microphone stream could not be opened")
            shared["status"] = "กำลังฟังคำขอเรื่องเล่า..."
            print(f"\nListening in {language['name']}...")
            recognizer.adjust_for_ambient_noise(source, duration=0.5)
            audio = recognizer.listen(source, timeout=5, phrase_time_limit=12)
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
                shared["status"] = "พร้อมฟังคำขอเรื่องเล่า..."
                return None, language_code, language_revision
            print(f"คุณ: {text}")
            return text, language_code, language_revision
    except sr.WaitTimeoutError:
        shared["status"] = "พร้อมฟังคำขอเรื่องเล่า..."
        return None, language_code, language_revision
    except sr.UnknownValueError:
        print("ไม่เข้าใจเสียงที่พูด")
        shared["status"] = "พร้อมฟังคำขอเรื่องเล่า..."
        return None, language_code, language_revision
    except sr.RequestError as error:
        print(f"บริการแปลงเสียงไม่พร้อมใช้งาน: {error}")
        shared["status"] = "บริการแปลงเสียงไม่พร้อมใช้งาน"
        return None, language_code, language_revision
    except (OSError, ValueError, RuntimeError, ImportError) as error:
        print(f"[Microphone] Audio input failed; check device selection and permissions: {error}")
        shared["status"] = f"ไมโครโฟนขัดข้อง: {error}"
        return None, language_code, language_revision


def answer_question(prompt_text: str, language_code: str, source: str) -> str:
    print("กำลังเรียบเรียงเรื่องเล่าธรรมะ...")
    cleaned_question = (
        normalize_thai_transcript(prompt_text) if language_code == "th" else prompt_text.strip()
    )
    language = LANGUAGES[language_code]

    story_prompt = (
        f"ช่วยเล่านิทานธรรมะสำหรับผู้สูงอายุเกี่ยวกับหัวข้อ {cleaned_question} "
        "ต้องเล่าให้ครบ 30 ถึง 40 ประโยคเต็ม ความยาวนี้เป็นข้อกำหนดสำคัญ ห้ามจบก่อนครบ 30 ประโยค "
        "ดำเนินเรื่องสามช่วงต่อเนื่อง ช่วงละประมาณ 10 ถึง 12 ประโยค แต่ห้ามแสดงการแบ่งช่วง "
        "เขียนเป็นเรื่องเล่าร้อยแก้วต่อเนื่องและใส่เครื่องหมายจุดท้ายประโยคเพื่อเว้นจังหวะการพูด "
        "ห้ามขึ้นบรรทัดใหม่ "
        "เริ่มที่เหตุการณ์ทันที ไม่ต้องเกริ่น ไม่ต้องตั้งชื่อเรื่อง "
        "ไม่ต้องแนะนำตัวละครแยกต่างหาก และห้ามแบ่งเป็นหัวข้อ รายการ หรือลำดับเลข "
        "ให้มีบทสนทนาตามธรรมชาติ และสอดแทรกข้อคิดกับคำอวยพรในตอนจบของเรื่องเดียวกัน "
        "ห้ามแยกย่อหน้าหรือหัวข้อสรุปข้อคิด"
        if language_code == "th"
        else f"Please create and tell a fresh, warm Dhamma story in 30 to 40 sentences with characters and heartfelt dialogue for senior listeners about: {cleaned_question}"
    )

    res = ollama.chat(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": language["system_prompt"]},
            {"role": "user", "content": story_prompt},
        ],
        think=False,
        keep_alive="30m",
        options={
            "num_predict": 1800,
            "temperature": 0.7,
            "top_p": 0.9,
        },
    )
    answer = " ".join(res["message"]["content"].replace("*", "").replace("#", "").split())
    log_dhamma_interaction(
        source=source,
        lang=language_code,
        model=MODEL_NAME,
        question=cleaned_question,
        answer=answer,
        matched_topic=None,
    )
    shared["last_answer"] = answer
    print(f"หุ่นยนต์: {answer}")
    return answer


def ask_llm(prompt_text: str, language_code: str, source: str = "microphone") -> str:
    return answer_question(prompt_text, language_code, source=source)


def _split_story_for_speech(text, max_characters=450):
    chunks = []
    current = ""
    for sentence in re.split(r"(?<=[.!?。！？])", text):
        while len(sentence) > max_characters:
            boundary = sentence.rfind(" ", 0, max_characters)
            if boundary <= 0:
                boundary = max_characters
            if current.strip():
                chunks.append(current)
                current = ""
            chunks.append(sentence[:boundary])
            sentence = sentence[boundary:]
        if current and len(current) + len(sentence) > max_characters:
            chunks.append(current)
            current = ""
        current += sentence
    if current.strip():
        chunks.append(current)
    return chunks


async def save_tts(
    text,
    voice_name,
    audio_path,
    rate=THAI_STORY_RATE,
    pitch=THAI_STORY_PITCH,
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


def _prepare_speech(text, lang_code):
    language = LANGUAGES[lang_code]
    studio_audio = synthesize_voice_studio_wav(text, lang_code)
    online_ready = (
        studio_audio is None
        and ROBOT_MODE != "offline"
        and edge_tts_available()
    )
    if studio_audio is None and ROBOT_MODE != "offline" and not online_ready:
        print("[TTS] Edge TTS endpoint unavailable; trying fallback TTS.")
    suffix = (
        ".wav"
        if studio_audio is not None
        else ".mp3"
        if online_ready
        else ".wav"
    )
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as audio_file:
        audio_path = audio_file.name

    try:
        speech_timing = []
        used_offline = studio_audio is None and not online_ready
        if studio_audio is not None:
            with open(audio_path, "wb") as audio_file:
                audio_file.write(studio_audio)
            print("[TTS] Using Voice Studio voice.")
            speech_timing = estimate_wav_timing(audio_path, text)
        elif online_ready:
            for attempt in range(3):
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
                except Exception as error:
                    print(
                        f"[TTS] Edge TTS attempt {attempt + 1}/3 failed: {error}"
                    )
                    if attempt == 2:
                        used_offline = True
                    else:
                        time.sleep(0.5)
        else:
            used_offline = True

        if used_offline:
            if os.path.exists(audio_path):
                os.remove(audio_path)
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as wav_file:
                audio_path = wav_file.name
            if not synthesize_fallback_wav(text, audio_path, lang_code):
                if lang_code == "th":
                    print(
                        "[TTS] No male Thai voice available. "
                        "Connect to Edge TTS or configure a male Thai Piper model."
                    )
                else:
                    print("[TTS] No voice is available for this language.")
                shared["status"] = "ไม่มีเสียงภาษาไทยที่ใช้งานได้"
                os.remove(audio_path)
                return None
            speech_timing = estimate_wav_timing(audio_path, text)
        return audio_path, speech_timing
    except Exception:
        if os.path.exists(audio_path):
            os.remove(audio_path)
        raise


def _play_prepared_speech(
    audio_path,
    speech_timing,
    expected_revision,
    playback_gate=None,
):
    if expected_revision != shared["language_revision"]:
        return
    if playback_gate is not None:
        playback_gate.wait()
    if expected_revision != shared["language_revision"]:
        return
    with audio_lock:
        if expected_revision != shared["language_revision"]:
            return
        shared["status"] = "กำลังเล่านิทานธรรมะ..."
        try:
            shared["speech_timing"] = speech_timing
            pygame.mixer.music.load(audio_path)
            pygame.mixer.music.set_volume(TTS_PLAYBACK_VOLUME)
            shared["speaking"] = True
            pygame.mixer.music.play(fade_ms=TTS_FADE_IN_MS)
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
                shared["status"] = "พร้อมฟังคำขอเรื่องเล่า..."


def speak(text, language_code=None, expected_revision=None, playback_gate=None):
    if expected_revision is None:
        expected_revision = shared["language_revision"]
    lang_code = language_code or shared["language"]
    prepared_speech = _prepare_speech(text, lang_code)
    if prepared_speech is None:
        return
    audio_path, speech_timing = prepared_speech
    try:
        _play_prepared_speech(
            audio_path,
            speech_timing,
            expected_revision,
            playback_gate,
        )
    finally:
        if os.path.exists(audio_path):
            os.remove(audio_path)


def speak_story(text, language_code=None, expected_revision=None):
    if expected_revision is None:
        expected_revision = shared["language_revision"]
    lang_code = language_code or shared["language"]
    chunks = _split_story_for_speech(text)
    if len(chunks) <= 1:
        speak(text, lang_code, expected_revision)
        return

    with ThreadPoolExecutor(max_workers=1) as executor:
        prepared_future = executor.submit(_prepare_speech, chunks[0], lang_code)
        for index in range(len(chunks)):
            prepared_speech = prepared_future.result()
            if prepared_speech is None:
                break
            audio_path, speech_timing = prepared_speech
            if (
                not shared["running"]
                or expected_revision != shared["language_revision"]
            ):
                if os.path.exists(audio_path):
                    os.remove(audio_path)
                break
            if index + 1 < len(chunks):
                prepared_future = executor.submit(
                    _prepare_speech,
                    chunks[index + 1],
                    lang_code,
                )
            try:
                _play_prepared_speech(
                    audio_path,
                    speech_timing,
                    expected_revision,
                )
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
        threading.Thread(
            target=speak_story,
            args=(answer, language_code, revision),
            daemon=True,
        ).start()
        return revision == shared["language_revision"]


def speak_project_material(language_code, revision):
    playlist = get_teachings_by_category(
        language_code,
        ("overview", "teaching_guide", "story"),
    )
    if not playlist:
        fallback = get_teaching_text("project_summary", language_code)
        title = get_teaching_title_by_key("project_summary", lang=language_code)
        playlist = [(title or "", fallback)] if fallback else []
    for title, content in playlist:
        if revision != shared["language_revision"]:
            break
        text = format_teaching_for_speech(title, content, language_code) if title else content
        shared["last_answer"] = text
        speak(text, language_code, revision)


def tell_random_teaching_for_topic(
    question: str,
    language_code: str,
    revision: int,
) -> None:
    cleaned_question = (
        normalize_thai_transcript(question) if language_code == "th" else question.strip()
    )
    db_hit = search_dhamma(
        cleaned_question,
        lang=language_code,
        categories=("story",),
    )
    matched_topic = db_hit is not None
    if db_hit is None:
        random_query = "สุ่มเรื่อง" if language_code == "th" else "random story"
        db_hit = search_dhamma(
            random_query,
            lang=language_code,
            categories=("story",),
        )
    if db_hit is None:
        print(f"[Dhamma DB] No stories available for language: {language_code}")
        if revision == shared["language_revision"]:
            message = LANGUAGES[language_code]["topic_unavailable"]
            shared["last_answer"] = message
            speak(message, language_code, revision)
        return
    if revision != shared["language_revision"]:
        return

    topic_key, content = db_hit
    title = get_teaching_title_by_key(topic_key, lang=language_code)
    if title:
        answer = format_teaching_for_speech(title, content, language_code)
    else:
        print(f"[Dhamma DB] Missing title for teaching: {topic_key}")
        answer = content

    acknowledgement_key = (
        "topic_acknowledgement"
        if matched_topic
        else "topic_fallback_acknowledgement"
    )
    acknowledgement = LANGUAGES[language_code][acknowledgement_key]
    if title:
        if language_code == "th":
            acknowledgement = (
                f"ได้ครับ เรื่องที่ตรงกับหัวข้อคือ {title} "
                "เดี๋ยวผมเล่าให้ฟังนะครับ"
                if matched_topic
                else f"ยังไม่พบเรื่องตรงกับหัวข้อ ผมขอเลือกเรื่อง {title} "
                "มาเล่าให้ฟังนะครับ"
            )
        else:
            acknowledgement = (
                f"The story that matches your topic is {title}. Let me tell it now."
                if matched_topic
                else f"I couldn't find an exact match, so I'll tell you {title} instead."
            )
    shared["last_answer"] = acknowledgement
    log_dhamma_interaction(
        source="microphone",
        lang=language_code,
        model=f"db:{topic_key}",
        question=cleaned_question,
        answer=answer,
        matched_topic=topic_key,
    )
    playback_gate = threading.Event()
    with ThreadPoolExecutor(max_workers=1) as executor:
        story_speech = executor.submit(
            speak,
            content,
            language_code,
            revision,
            playback_gate,
        )
        try:
            speak(acknowledgement, language_code, revision)
            if revision == shared["language_revision"]:
                shared["last_answer"] = answer
        finally:
            playback_gate.set()
        story_speech.result()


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
    # อุ่นเครื่องโมเดลรอไว้ตั้งแต่หุ่นยนต์เริ่มพูดเกริ่น
    threading.Thread(target=warm_up_llm, daemon=True).start()

    active_language = shared["language"]
    active_revision = shared["language_revision"]
    awaiting_initial_topic = active_revision == 0
    if active_revision == 0:
        greeting = get_teaching_text("greeting", active_language) or LANGUAGES[active_language]["greeting"]
        shared["last_answer"] = greeting
        speak(greeting, active_language, active_revision)
        if shared["language_revision"] == active_revision:
            prompt = LANGUAGES[active_language]["topic_prompt"]
            shared["last_answer"] = prompt
            speak(prompt, active_language, active_revision)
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
            if awaiting_initial_topic and shared["language_revision"] == active_revision:
                prompt = LANGUAGES[active_language]["topic_prompt"]
                shared["last_answer"] = prompt
                speak(prompt, active_language, active_revision)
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
            if awaiting_initial_topic and shared["language_revision"] == active_revision:
                prompt = LANGUAGES[active_language]["topic_prompt"]
                shared["last_answer"] = prompt
                speak(prompt, active_language, active_revision)
            continue
        if not question:
            continue

        language = LANGUAGES[active_language]
        if any(phrase in question.casefold() for phrase in language["exit_phrases"]):
            speak(language["shutdown"], active_language, active_revision)
            shared["running"] = False
            break

        awaiting_initial_topic = False
        ack = (
            f"ได้ครับ เดี๋ยวผมเตรียมเรื่องเกี่ยวกับ {question} "
            "มาเล่าให้ฟังอย่างสบาย ๆ นะครับ"
            if active_language == "th"
            else f"Of course. I will prepare a gentle story about {question} and share it with you."
        )

        # ให้ LLM แต่งเรื่องจนเสร็จสมบูรณ์ในพื้นหลัง ขนานไปกับตอนที่หุ่นยนต์พูดตอบรับ
        with ThreadPoolExecutor(max_workers=1) as executor:
            story_future = executor.submit(ask_llm, question, active_language, "microphone")
            speak(ack, active_language, active_revision)
            try:
                answer = story_future.result()
            except (ollama.ResponseError, httpx.HTTPError, OSError) as error:
                print(f"[LLM] Story generation failed with '{MODEL_NAME}': {error}")
                shared["status"] = "เรียกใช้โมเดลแต่งเรื่องไม่สำเร็จ กรุณาตรวจสอบ Ollama"
                error_message = (
                    "ขออภัยครับ ตอนนี้เรียกใช้โมเดลแต่งเรื่องไม่ได้ "
                    "กรุณาตรวจสอบบริการ Ollama แล้วลองใหม่อีกครั้ง"
                    if active_language == "th"
                    else "Sorry, I could not reach the story model. Please check Ollama and try again."
                )
                speak(error_message, active_language, active_revision)
                continue

        if shared["language_revision"] == active_revision and answer:
            speak_story(answer, active_language, active_revision)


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
<title>หุ่นยนต์เล่านิทานธรรมะเรื่องยาวสำหรับผู้สูงอายุ</title>
<style>
body { font: 20px sans-serif; max-width: 780px; margin: 2rem auto; padding: 0 1rem; background: #12161e; color: #f8fafc; }
h1 { color: #fde68a; }
textarea, select { box-sizing: border-box; width: 100%; padding: .75rem; font: inherit; border-radius: 8px; border: 1px solid #334155; background: #1e293b; color: #f8fafc; }
textarea { min-height: 7rem; margin-top: .75rem; }
button { margin-top: .75rem; padding: .75rem 1.2rem; font: inherit; font-weight: bold; border-radius: 8px; border: none; background: #38bdf8; color: #0f172a; cursor: pointer; }
#status { white-space: pre-wrap; line-height: 1.7; background: #1e293b; padding: 1.2rem; border-radius: 10px; margin-top: 1rem; }
</style>
</head>
<body>
<h1>หุ่นยนต์เล่านิทานธรรมะเรื่องยาวสำหรับผู้สูงอายุ</h1>
<form id="ask-form">
<label for="speech-language">ภาษาที่ใช้เล่าเรื่อง</label>
<select id="speech-language">
<option value="th-TH">ไทย</option>
<option value="en-US">English</option>
</select>
<button id="voice" type="button">พูดขอเรื่องเล่าด้วยเสียง</button>
<textarea id="question" maxlength="1000" required placeholder="พิมพ์หรือพูดหัวข้อเรื่องเล่าธรรมะที่อยากฟัง เช่น ความรัก ครอบครัว การปล่อยวาง..."></textarea>
<button id="submit" type="submit">ให้หุ่นยนต์เล่านิทานธรรมะ</button>
</form>
<p id="status" role="status">กดปุ่มพูดขอเรื่องเล่าหรือพิมพ์หัวข้อที่อยากฟังได้เลยครับ</p>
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
  voiceButton.textContent = voiceConversation ? "หยุดพูดคุยด้วยเสียง" : "พูดขอเรื่องเล่าด้วยเสียง";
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
  status.textContent = "เบราว์เซอร์ไม่รองรับการถามด้วยเสียง สามารถพิมพ์หัวข้อเรื่องเล่าได้ครับ";
} else {
  recognition = new SpeechRecognition();
  recognition.continuous = false;
  recognition.interimResults = false;

  recognition.onstart = () => {
    recognitionStarting = false;
    recognitionActive = true;
    status.textContent = "กำลังฟังหัวข้อเรื่องเล่า...";
  };
  recognition.onresult = (event) => {
    question.value = event.results[0][0].transcript.trim();
    form.requestSubmit();
  };
  recognition.onerror = (event) => {
    status.textContent = "แปลงเสียงไม่สำเร็จ สามารถพิมพ์หัวข้อเรื่องเล่าแทนได้ครับ";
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
      status.textContent = requestPending ? "จะหยุดฟังหลังจบเรื่องเล่านี้" : "หยุดพูดคุยด้วยเสียงแล้วครับ";
    } else {
      voiceConversation = true;
      status.textContent = "กำลังเริ่มฟัง...";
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
  status.textContent = "กำลังเรียบเรียงนิทานธรรมะเรื่องยาว โปรดรอสักครู่...";
  try {
    const response = await fetch("/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question: question.value })
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.message || "ส่งคำขอไม่สำเร็จ");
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
            self._send_json(502, "Could not generate or speak the story")
            return
        if not answered:
            self._send_json(409, "Robot language changed; please send the request again")
            return
        self._send_json(200, f"เรื่องเล่าธรรมะ:\n\n{shared['last_answer']}")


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
        f"Remote Dhamma Storyteller listening on port {port}. "
        f"Open http://<robot-private-ip>:{port} from the same LAN."
    )
    return server


def ui_loop():
    pygame.init()
    if not pygame.mixer.get_init():
        pygame.mixer.init()
    screen = pygame.display.set_mode((800, 480))
    remote_server = start_remote_chat_server()
    pygame.display.set_caption("Step 1 Dhamma Storyteller - T: Thai | E: English")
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
                        f"Step 1 Dhamma Storyteller - "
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
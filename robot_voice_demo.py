import asyncio
import math
import os
import tempfile
import time

import edge_tts
import pygame

from robot_tts import (
    THAI_STORY_PITCH,
    THAI_STORY_RATE,
    THAI_STORY_VOICE,
    edge_tts_available,
    synthesize_fallback_wav,
    synthesize_voice_studio_wav,
)

ROBOT_MODE = os.getenv("ROBOT_MODE", "auto").strip().lower()
THAI_GREETING = "สวัสดีครับ ผมคือหุ่นยนต์เสียงพูด กดปุ่มเว้นวรรคเพื่อฟังซ้ำครับ"
ENGLISH_GREETING = "Warm greetings. I am your talking robot. Press Space to hear me again."


def prepare_voice(audio_dir: str, language_code: str) -> tuple[str, str]:
    greeting = THAI_GREETING if language_code == "th" else ENGLISH_GREETING
    is_thai = language_code == "th"
    voice = THAI_STORY_VOICE if is_thai else "en-US-GuyNeural"
    studio_audio = synthesize_voice_studio_wav(greeting, language_code)
    if studio_audio is not None:
        wav_path = os.path.join(audio_dir, f"robot-greeting-{language_code}.wav")
        with open(wav_path, "wb") as audio_file:
            audio_file.write(studio_audio)
        return wav_path, f"{language_code} Voice Studio voice"
    if ROBOT_MODE != "offline" and edge_tts_available():
        mp3_path = os.path.join(audio_dir, f"robot-greeting-{language_code}.mp3")
        for attempt in range(2):
            try:
                asyncio.run(
                    edge_tts.Communicate(
                        greeting,
                        voice,
                        rate=THAI_STORY_RATE if is_thai else "-10%",
                        pitch=THAI_STORY_PITCH if is_thai else "+0Hz",
                    ).save(mp3_path)
                )
                if os.path.getsize(mp3_path) > 0:
                    return mp3_path, f"{language_code} online voice"
                raise RuntimeError("Edge TTS returned an empty audio file")
            except Exception as error:
                print(f"[TTS] {language_code} voice attempt {attempt + 1} failed: {error}")
                if attempt == 0:
                    time.sleep(0.5)

    local_path = os.path.join(audio_dir, f"robot-greeting-{language_code}.wav")
    if synthesize_fallback_wav(greeting, local_path, language_code):
        return local_path, f"{language_code} fallback voice"

    if is_thai:
        raise RuntimeError(
            "No male Thai voice is available. "
            "Connect to Edge TTS or configure a male Thai Piper model."
        )
    raise RuntimeError("No voice is available. Connect to the internet or install a local Piper model.")


def draw_robot(screen: pygame.Surface, speaking: bool) -> None:
    width, height = screen.get_size()
    screen.fill((18, 22, 30))

    eye_y = int(height * 0.41)
    eye_radius = int(min(width, height) * 0.095)
    for eye_x in (int(width * 0.34), int(width * 0.66)):
        pygame.draw.ellipse(
            screen,
            (120, 210, 255),
            (
                eye_x - eye_radius,
                eye_y - eye_radius,
                eye_radius * 2,
                eye_radius * 2,
            ),
        )

    mouth_x = width // 2
    mouth_y = int(height * 0.79)
    mouth_width = int(width * 0.16)
    if speaking:
        openness = abs(math.sin(pygame.time.get_ticks() / 75)) * 0.9
        mouth_height = max(8, int(height * 0.14 * openness))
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


def main() -> None:
    pygame.init()
    if not pygame.mixer.get_init():
        pygame.mixer.init()

    screen = pygame.display.set_mode((1200, 640))
    pygame.display.set_caption("🤖 Lab Talking Robot - T: Thai | E: English")
    clock = pygame.time.Clock()
    running = True

    try:
        with tempfile.TemporaryDirectory() as audio_dir:
            language_code = "th"
            draw_robot(screen, False)
            pygame.display.flip()
            voice_path, voice_status = prepare_voice(audio_dir, language_code)
            print(f"[TTS] Playing {voice_status}.")
            pygame.mixer.music.load(voice_path)
            pygame.mixer.music.play()

            while running:
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        running = False
                    elif event.type == pygame.KEYDOWN:
                        if event.key == pygame.K_ESCAPE:
                            running = False
                        elif event.key == pygame.K_SPACE:
                            pygame.mixer.music.play()
                        elif event.key in (pygame.K_t, pygame.K_e):
                            selected_language = (
                                "th" if event.key == pygame.K_t else "en"
                            )
                            if selected_language != language_code:
                                pygame.mixer.music.stop()
                                pygame.mixer.music.unload()
                                language_code = selected_language
                                voice_path, voice_status = prepare_voice(
                                    audio_dir,
                                    language_code,
                                )
                                print(f"[TTS] Playing {voice_status}.")
                                pygame.mixer.music.load(voice_path)
                                pygame.mixer.music.play()

                draw_robot(screen, pygame.mixer.music.get_busy())
                pygame.display.flip()
                clock.tick(30)
            pygame.mixer.music.stop()
            pygame.mixer.music.unload()
    finally:
        pygame.quit()


if __name__ == "__main__":
    main()

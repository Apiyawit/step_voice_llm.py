import asyncio
import edge_tts
import pygame
import os

VOICE = "th-TH-NiwatNeural"

async def create_voice(text):
    communicate = edge_tts.Communicate(
        text,
        VOICE,
        rate="-18%",
        volume="-10%",
        pitch="+0Hz"
    )

    await communicate.save("dhamma.mp3")

def speak(text):
    asyncio.run(create_voice(text))

    pygame.mixer.init()
    pygame.mixer.music.load("dhamma.mp3")
    pygame.mixer.music.play()

    while pygame.mixer.music.get_busy():
        pygame.time.Clock().tick(10)

# เรื่องธรรมะ
story = """
สวัสดีครับ ยินดีต้อนรับสู่มุมแห่งความสงบ

วันนี้เราจะมาฟังธรรมะเรื่องการปล่อยวางกันนะครับ

ชีวิตของคนเรานั้นเต็มไปด้วยความเปลี่ยนแปลง และไม่มีสิ่งใดคงอยู่ตลอดไป

เมื่อเราเรียนรู้ที่จะปล่อยวาง ใจก็จะค่อย ๆ สงบลง และพบกับความสุขที่แท้จริง

ขอให้ทุกท่านมีสติ และพบกับความสุขในทุก ๆ วันนะครับ
"""

speak(story)
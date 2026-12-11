import datetime
import os
import re
import sqlite3
import threading
from contextlib import contextmanager
from typing import Generator, Optional

DEFAULT_DB_PATH = os.getenv("DHAMMA_DB_PATH", "dhamma.db")
_db_write_lock = threading.Lock()

INITIAL_TEACHINGS = [
    # --- ภาษาไทย (th) ---
    {
        "lang": "th",
        "topic_key": "project_summary",
        "category": "overview",
        "title": "สรุปหลักธรรมสำคัญ",
        "keywords": "หลักธรรม,สรุปธรรมะ,ธรรมะทั้งหมด,สอนธรรมะหน่อย,สอนธรรมะให้หน่อย,สอนธรรมหน่อย,ช่วยสอนธรรมะหน่อย",
        "sort_order": 0,
        "content": (
            "หลักธรรมสำคัญที่นำมาฝากกัน คือ สติ ความกตัญญู และความเมตตา "
            "หนึ่ง มีสติรู้ตัวอยู่กับปัจจุบัน ลมหายใจเข้าออก และสิ่งที่กำลังทำ "
            "สอง รู้จักกตัญญูกตเวทีต่อผู้มีพระคุณและสิ่งดีงามรอบตัว "
            "สาม มีเมตตาและให้อภัย ลดความโกรธและความยึดมั่นในใจ "
            "และสี่ พากเพียรทำกุศล ละเว้นความชั่ว และทำจิตใจให้ผ่องใสครับ"
        ),
    },
    {
        "lang": "th",
        "topic_key": "teaching_guide_1",
        "category": "teaching_guide",
        "title": "บทสอนธรรมะชุดที่ 1 สติและความสงบ",
        "keywords": "ชุดที่ 1,ชุดที่หนึ่ง,สติ,ลมหายใจ,ฟุ้งซ่าน,สอนชุดที่ 1",
        "sort_order": 1,
        "content": (
            "บทสอนธรรมะชุดที่หนึ่ง สติและความสงบในชีวิตประจำวัน "
            "เน้นการรู้ลมหายใจเข้าออก การตั้งสติเมื่อใจฟุ้งซ่าน "
            "การไม่ไหลตามอารมณ์โกรธหรือกังวล และการกลับมาอยู่กับปัจจุบันครับ"
        ),
    },
    {
        "lang": "th",
        "topic_key": "teaching_guide_2",
        "category": "teaching_guide",
        "title": "บทสอนธรรมะชุดที่ 2 การปล่อยวางและเมตตา",
        "keywords": "ชุดที่ 2,ชุดที่สอง,ปล่อยวาง,เมตตา,ทางสายกลาง,ให้อภัย,สอนชุดที่ 2",
        "sort_order": 2,
        "content": (
            "บทสอนธรรมะชุดที่สอง การปล่อยวาง ความเมตตา และทางสายกลาง "
            "เน้นการยอมรับสิ่งที่ผ่านไปแล้ว การแผ่เมตตาและให้อภัย "
            "การเดินสายกลางไม่ตึงหรือหย่อนเกินไป และการหมั่นทำความดีให้สม่ำเสมอครับ"
        ),
    },
    {
        "lang": "th",
        "topic_key": "teaching_guide_3",
        "category": "teaching_guide",
        "title": "บทสอนธรรมะชุดที่ 3 ความกตัญญูและขันติ",
        "keywords": "ชุดที่ 3,ชุดที่สาม,กตัญญู,ขันติ,ความอดทน,สอนชุดที่ 3",
        "sort_order": 3,
        "content": (
            "บทสอนธรรมะชุดที่สาม ความกตัญญู ขันติ และอิทธิบาทสี่ "
            "เน้นการระลึกถึงพระคุณของผู้มีอุปการะคุณ การอดทนอดกลั้นต่อคำพูดและการกระทำ "
            "การมีความพอใจรักในสิ่งที่ดีงาม มีความเพียรพยายาม ตั้งใจจริง และหมั่นพิจารณาหาเหตุผลครับ"
        ),
    },
    {
        "lang": "th",
        "topic_key": "teaching_guide_4",
        "category": "teaching_guide",
        "title": "บทสอนธรรมะชุดที่ 4 การเข้าใจความทุกข์",
        "keywords": "ชุดที่ 4,ชุดที่สี่,ดับทุกข์,อริยสัจ,ความทุกข์,ศีล สมาธิ ปัญญา,สอนชุดที่ 4",
        "sort_order": 4,
        "content": (
            "บทสอนธรรมะชุดที่สี่ การเข้าใจความทุกข์ หนทางดับทุกข์ และใจที่ผ่องใส "
            "เน้นการรู้จักสาเหตุของความทุกข์คือความอยากและความยึดมั่น "
            "การฝึกตนให้มีศีล สมาธิ และปัญญา เพื่อคลายความเร่าร้อนในใจ "
            "และการละเว้นความชั่ว ทำความดี และทำจิตใจให้บริสุทธิ์ผ่องใสครับ"
        ),
    },
    {
        "lang": "th",
        "topic_key": "eightfold_path",
        "category": "doctrine",
        "title": "อริยมรรคมีองค์ 8",
        "keywords": "มรรค 8,มรรค8,มรรคแปด,อริยมรรคมีองค์แปด,อริยมรรค 8,อริยมรรค8",
        "sort_order": 10,
        "content": (
            "มรรค 8 หรืออริยมรรคมีองค์แปด ประกอบด้วย "
            "1. สัมมาทิฏฐิ 2. สัมมาสังกัปปะ 3. สัมมาวาจา 4. สัมมากัมมันตะ "
            "5. สัมมาอาชีวะ 6. สัมมาวายามะ 7. สัมมาสติ และ 8. สัมมาสมาธิครับ"
        ),
    },
    {
        "lang": "th",
        "topic_key": "iddhipada_four",
        "category": "doctrine",
        "title": "อิทธิบาท 4",
        "keywords": "อิทธิบาท 4,อิทธิบาท4,อิทธิบาทสี่,หลักธรรมแห่งความสำเร็จ",
        "sort_order": 11,
        "content": (
            "อิทธิบาท 4 คือหลักธรรมแห่งความสำเร็จ ประกอบด้วย "
            "1. ฉันทะ คือความพอใจในสิ่งที่ทำ 2. วิริยะ คือความเพียร "
            "3. จิตตะ คือความตั้งใจเอาใจใส่ และ 4. วิมังสา คือการไตร่ตรองตรวจสอบครับ"
        ),
    },
    {
        "lang": "th",
        "topic_key": "five_precepts",
        "category": "doctrine",
        "title": "ศีล 5",
        "keywords": "ศีล 5,ศีล5,ศีลห้า,เบญจศีล",
        "sort_order": 12,
        "content": (
            "ศีล 5 คือข้อปฏิบัติพื้นฐานเพื่อการอยู่ร่วมกันอย่างสงบสุข ประกอบด้วย "
            "1. เว้นจากการฆ่าสัตว์ 2. เว้นจากการลักทรัพย์ 3. เว้นจากการประพฤติผิดในกาม "
            "4. เว้นจากการพูดเท็จ และ 5. เว้นจากการดื่มสุราและของมึนเมาครับ"
        ),
    },
    {
        "lang": "th",
        "topic_key": "brahmavihara_four",
        "category": "doctrine",
        "title": "พรหมวิหาร 4",
        "keywords": "พรหมวิหาร 4,พรหมวิหาร4,พรหมวิหารสี่,เมตตา กรุณา มุทิตา อุเบกขา",
        "sort_order": 13,
        "content": (
            "พรหมวิหาร 4 คือธรรมประจำใจอันประเสริฐ ประกอบด้วย "
            "1. เมตตา ความรักใคร่ปรารถนาให้ผู้อื่นเป็นสุข 2. กรุณา ความสงสารคิดช่วยให้พ้นทุกข์ "
            "3. มุทิตา ความพลอยยินดีเมื่อผู้อื่นได้ดี และ 4. อุเบกขา ความวางใจเป็นกลางครับ"
        ),
    },
    # --- ภาษาอังกฤษ (en) ---
    {
        "lang": "en",
        "topic_key": "project_summary",
        "category": "overview",
        "title": "Key Dhamma Principles",
        "keywords": "dhamma,teach dhamma,dhamma teaching,teach me dhamma,summary",
        "sort_order": 0,
        "content": (
            "Key Dhamma principles to share today are mindfulness, gratitude, and loving kindness. "
            "One, stay mindful in the present moment, aware of the breath and whatever you are doing. "
            "Two, cultivate gratitude toward those who have helped you and the good things around you. "
            "Three, practice loving kindness and forgiveness to ease anger and attachment in the mind. "
            "And four, strive to do wholesome deeds, avoid unwholesome actions, and keep the mind pure and clear."
        ),
    },
    {
        "lang": "en",
        "topic_key": "teaching_guide_1",
        "category": "teaching_guide",
        "title": "Teaching Set 1: Mindfulness and Peace",
        "keywords": "set 1,guide 1,mindfulness,breathing,present moment",
        "sort_order": 1,
        "content": (
            "Dhamma teaching set one covers mindfulness and peace in daily life. "
            "It focuses on awareness of breathing in and out, grounding the mind when distracted, "
            "not being swept away by anger or worry, and returning to the present moment."
        ),
    },
    {
        "lang": "en",
        "topic_key": "teaching_guide_2",
        "category": "teaching_guide",
        "title": "Teaching Set 2: Letting Go and Loving Kindness",
        "keywords": "set 2,guide 2,letting go,loving kindness,middle way,forgiveness",
        "sort_order": 2,
        "content": (
            "Dhamma teaching set two covers letting go, loving kindness, and the middle way. "
            "It focuses on accepting what has passed, radiating loving kindness and forgiveness, "
            "walking the middle way without being too tense or too lax, and practicing goodness steadily."
        ),
    },
    {
        "lang": "en",
        "topic_key": "teaching_guide_3",
        "category": "teaching_guide",
        "title": "Teaching Set 3: Gratitude and Patience",
        "keywords": "set 3,guide 3,gratitude,patience",
        "sort_order": 3,
        "content": (
            "Dhamma teaching set three covers gratitude, patience, and the four bases of accomplishment. "
            "It focuses on remembering the kindness of benefactors, enduring harsh words and actions with patience, "
            "and nurturing wholesome desire, perseverance, wholehearted intention, and careful investigation."
        ),
    },
    {
        "lang": "en",
        "topic_key": "teaching_guide_4",
        "category": "teaching_guide",
        "title": "Teaching Set 4: Understanding Suffering",
        "keywords": "set 4,guide 4,suffering,four noble truths",
        "sort_order": 4,
        "content": (
            "Dhamma teaching set four covers understanding suffering, the path to ending suffering, and a bright mind. "
            "It focuses on recognizing craving and attachment as roots of suffering, "
            "cultivating virtue, concentration, and wisdom to calm inner heat, "
            "and avoiding evil, doing good, and purifying the mind."
        ),
    },
    {
        "lang": "en",
        "topic_key": "eightfold_path",
        "category": "doctrine",
        "title": "The Noble Eightfold Path",
        "keywords": "eightfold path,noble eightfold path",
        "sort_order": 10,
        "content": (
            "The Noble Eightfold Path consists of 1. Right View, 2. Right Intention, "
            "3. Right Speech, 4. Right Action, 5. Right Livelihood, 6. Right Effort, "
            "7. Right Mindfulness, and 8. Right Concentration."
        ),
    },
    {
        "lang": "en",
        "topic_key": "iddhipada_four",
        "category": "doctrine",
        "title": "Four Bases of Accomplishment",
        "keywords": "iddhipada,four bases of accomplishment",
        "sort_order": 11,
        "content": (
            "The four bases of accomplishment are 1. Chanda (desire), 2. Viriya (effort), "
            "3. Citta (focused intention), and 4. Vimamsa (investigation)."
        ),
    },
    {
        "lang": "en",
        "topic_key": "five_precepts",
        "category": "doctrine",
        "title": "The Five Precepts",
        "keywords": "five precepts,5 precepts",
        "sort_order": 12,
        "content": (
            "The Five Precepts are training rules for harmonious living: "
            "1. Abstaining from killing living beings, 2. Abstaining from stealing, "
            "3. Abstaining from sexual misconduct, 4. Abstaining from false speech, "
            "and 5. Abstaining from intoxicants that cloud the mind."
        ),
    },
    {
        "lang": "en",
        "topic_key": "brahmavihara_four",
        "category": "doctrine",
        "title": "Four Sublime States",
        "keywords": "brahmavihara,four sublime states,four immeasurables",
        "sort_order": 13,
        "content": (
            "The Four Sublime States are 1. Metta (loving-kindness), "
            "2. Karuna (compassion), 3. Mudita (sympathetic joy), "
            "and 4. Upekkha (equanimity)."
        ),
    },
]


def normalize_thai_transcript(transcript: str) -> str:
    """ปรับแก้คำพ้องเสียงและคำธรรมะที่ระบบถอดเสียงมักสะกดคลาดเคลื่อน"""
    normalized = " ".join(transcript.strip().split())
    if not normalized:
        return normalized

    compact = normalized.replace(" ", "")
    dhamma_intents = (
        "สอนธรรมะหน่อย",
        "สอนธรรมหน่อย",
        "สอนคำธรรมะหน่อย",
        "สอนคำมากหน่อย",
        "สอนธรรมะให้หน่อย",
    )
    if compact in tuple(text.replace(" ", "") for text in dhamma_intents):
        return "สอนธรรมะหน่อย"

    normalized = normalized.replace("สอนคำมากหน่อย", "สอนธรรมะหน่อย")
    normalized = normalized.replace("สอนคำธรรมะหน่อย", "สอนธรรมะหน่อย")
    normalized = normalized.replace("สอนธรรมหน่อย", "สอนธรรมะหน่อย")
    normalized = re.sub(
        r"(?<![ก-ฮ])(?:ศีล|สิล|สิ่ล|สิ์ล|สิ้น|สิ่น|สีน|สิ็น)\s*(?:ห้า|5)",
        "ศีล 5",
        normalized,
    )

    dhamma_terms = (
        ("สังขาร", ("สังขา", "สังการ", "สังการ์")),
        ("อริยสัจ", ("อริยสัด", "อริยสัตว์", "อริยชัด")),
        ("สมาธิ", ("สมาดิ", "สมาทิ")),
        ("ปัญญา", ("บัญญา",)),
        ("เมตตา", ("เมตา",)),
        ("ขันติ", ("ขันตี",)),
        ("ไตรสิกขา", ("ไตรศิกขา",)),
        ("อุปถัมภ์", ("อุปถัมภ",)),
    )
    for correct, variants in dhamma_terms:
        for variant in variants:
            if variant != correct:
                normalized = normalized.replace(variant, correct)
    return normalized


@contextmanager
def _connect(
    db_path: str = DEFAULT_DB_PATH,
) -> Generator[sqlite3.Connection, None, None]:
    conn = sqlite3.connect(db_path, timeout=10.0)
    conn.row_factory = sqlite3.Row
    try:
        with conn:
            yield conn
    finally:
        conn.close()


def init_db(db_path: str = DEFAULT_DB_PATH) -> None:
    """สร้างตารางฐานข้อมูลธรรมะและเติมข้อมูลเริ่มต้นหากยังไม่มี"""
    with _db_write_lock, _connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS dhamma_teachings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                lang TEXT NOT NULL,
                topic_key TEXT NOT NULL,
                category TEXT NOT NULL DEFAULT 'general',
                title TEXT NOT NULL,
                keywords TEXT NOT NULL DEFAULT '',
                content TEXT NOT NULL,
                sort_order INTEGER NOT NULL DEFAULT 100,
                UNIQUE(lang, topic_key)
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS dhamma_interactions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                source TEXT NOT NULL,
                lang TEXT NOT NULL,
                model TEXT NOT NULL,
                question TEXT NOT NULL,
                answer TEXT NOT NULL,
                matched_topic TEXT
            )
            """
        )
        for item in INITIAL_TEACHINGS:
            conn.execute(
                """
                INSERT OR IGNORE INTO dhamma_teachings
                    (lang, topic_key, category, title, keywords, content, sort_order)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    item["lang"],
                    item["topic_key"],
                    item["category"],
                    item["title"],
                    item["keywords"],
                    item["content"],
                    item["sort_order"],
                ),
            )
        conn.execute(
            """
            UPDATE dhamma_teachings
            SET keywords = REPLACE(
                REPLACE(keywords, ',สอนคำธรรมะหน่อย', ''),
                ',สอนคำมากหน่อย',
                ''
            )
            WHERE lang = 'th' AND topic_key = 'project_summary'
            """
        )
        conn.commit()


def upsert_teaching(
    lang: str,
    topic_key: str,
    title: str,
    content: str,
    category: str = "general",
    keywords: str = "",
    sort_order: int = 100,
    db_path: str = DEFAULT_DB_PATH,
) -> None:
    """เพิ่มหรืออัปเดตบทสอนธรรมะลงฐานข้อมูล"""
    with _db_write_lock, _connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO dhamma_teachings
                (lang, topic_key, category, title, keywords, content, sort_order)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(lang, topic_key) DO UPDATE SET
                category = excluded.category,
                title = excluded.title,
                keywords = excluded.keywords,
                content = excluded.content,
                sort_order = excluded.sort_order
            """,
            (lang, topic_key, category, title, keywords, content, sort_order),
        )
        conn.commit()


def get_teaching_by_key(
    topic_key: str,
    lang: str = "th",
    db_path: str = DEFAULT_DB_PATH,
) -> Optional[str]:
    """ดึงเนื้อหาธรรมะจาก topic_key เช่น 'project_summary' หรือ 'teaching_guide_1'"""
    with _connect(db_path) as conn:
        row = conn.execute(
            "SELECT content FROM dhamma_teachings WHERE lang = ? AND topic_key = ?",
            (lang, topic_key),
        ).fetchone()
        return row["content"] if row else None


def get_playlist_by_category(
    lang: str = "th",
    categories: tuple[str, ...] = ("overview", "teaching_guide"),
    limit: Optional[int] = None,
    db_path: str = DEFAULT_DB_PATH,
) -> list[str]:
    """ดึงรายการบทสอนตามหมวดหมู่และเรียงตาม sort_order สำหรับอ่านต่อเนื่อง"""
    placeholders = ",".join("?" for _ in categories)
    query = (
        f"SELECT content FROM dhamma_teachings "
        f"WHERE lang = ? AND category IN ({placeholders}) "
        f"ORDER BY sort_order ASC, id ASC"
    )
    params: list[object] = [lang, *categories]
    if limit is not None:
        query += " LIMIT ?"
        params.append(limit)

    with _connect(db_path) as conn:
        rows = conn.execute(query, params).fetchall()
        return [row["content"] for row in rows]


def search_dhamma(
    question: str,
    lang: str = "th",
    db_path: str = DEFAULT_DB_PATH,
) -> Optional[tuple[str, str]]:
    """
    ค้นหาธรรมะที่ตรงกับคำถามจาก keywords ในฐานข้อมูล
    คืนค่า (topic_key, content) หรือ None หากไม่พบ
    """
    normalized = question.casefold().strip()
    if not normalized:
        return None

    with _connect(db_path) as conn:
        rows = conn.execute(
            "SELECT topic_key, title, keywords, content FROM dhamma_teachings WHERE lang = ? ORDER BY sort_order ASC",
            (lang,),
        ).fetchall()

    best_match: Optional[tuple[int, str, str]] = None
    for row in rows:
        raw_keywords = [k.strip().casefold() for k in row["keywords"].split(",") if k.strip()]
        title_kw = row["title"].strip().casefold()
        if title_kw:
            raw_keywords.append(title_kw)
            title_parts = title_kw.rsplit(maxsplit=1)
            if len(title_parts) == 2 and title_parts[1].isdigit():
                raw_keywords.append(title_parts[0])

        for kw in raw_keywords:
            if kw in normalized:
                score = len(kw)  # เลือกคำค้นที่ยาวและเจาะจงที่สุดก่อน
                if best_match is None or score > best_match[0]:
                    best_match = (score, row["topic_key"], row["content"])

    if best_match is not None:
        return best_match[1], best_match[2]
    return None


def log_dhamma_interaction(
    source: str,
    lang: str,
    model: str,
    question: str,
    answer: str,
    matched_topic: Optional[str] = None,
    db_path: str = DEFAULT_DB_PATH,
) -> None:
    """บันทึกประวัติคำถาม-คำตอบลงตาราง dhamma_interactions"""
    timestamp = datetime.datetime.now().isoformat(timespec="seconds")
    with _db_write_lock, _connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO dhamma_interactions
                (timestamp, source, lang, model, question, answer, matched_topic)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (timestamp, source, lang, model, question, answer, matched_topic),
        )
        conn.commit()


def get_recent_interactions(
    limit: int = 20,
    db_path: str = DEFAULT_DB_PATH,
) -> list[dict[str, Optional[str]]]:
    """ดึงประวัติคำถาม-คำตอบล่าสุดจาก dhamma_interactions"""
    with _connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT timestamp, source, lang, model, question, answer, matched_topic
            FROM dhamma_interactions
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
        return [dict(row) for row in rows]


if __name__ == "__main__":
    init_db()
    print(f"Initialized Dhamma database at '{DEFAULT_DB_PATH}' successfully.")
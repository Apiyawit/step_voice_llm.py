import sqlite3
import tempfile
import unittest
from pathlib import Path

from dhamma_db import (
    get_playlist_by_category,
    get_recent_interactions,
    get_teaching_by_key,
    get_teaching_title_by_key,
    get_teachings_by_category,
    init_db,
    log_dhamma_interaction,
    normalize_thai_transcript,
    search_dhamma,
    upsert_teaching,
)


class SearchDhammaTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = str(Path(self.temp_dir.name) / "dhamma.db")
        init_db(self.db_path)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_counted_doctrine_and_long_story_matches(self):
        cases = (
            ("อิทธิบาทมีอะไรบ้าง", "iddhipada_four", 700),
            ("ศีล", "five_precepts", 700),
            ("พรหมวิหาร", "brahmavihara_four", 700),
            ("เล่าเรื่องความรักให้ฟังหน่อย", "teaching_guide_1", 1500),
            ("เล่าเรื่องการปล่อยวางก้อนหิน", "teaching_guide_2", 1500),
            ("ขอฟังเรื่องชามไม้", "teaching_guide_3", 1500),
            ("เล่าเรื่องตะเกียงน้ำมัน", "teaching_guide_4", 1500),
            ("เล่าเรื่องข้าวหนึ่งทัพพี", "story_generosity_rice", 1200),
            ("เล่าเรื่องต้นไทรใหญ่", "story_old_banyan_tree", 1200),
        )
        for question, expected_topic, min_length in cases:
            with self.subTest(question=question):
                result = search_dhamma(question, db_path=self.db_path)
                if result is None:
                    self.fail(f"No Dhamma story found for {question!r}")
                self.assertEqual(result[0], expected_topic)
                self.assertGreater(len(result[1]), min_length)

    def test_story_category_filter_and_random_fallback(self):
        matching_story = search_dhamma(
            "เล่าเรื่องความรักให้ฟังหน่อย",
            lang="th",
            db_path=self.db_path,
            categories=("story",),
        )
        if matching_story is None:
            self.fail("No story matched the requested love topic")

        random_story = search_dhamma(
            "สุ่มเรื่อง",
            lang="th",
            db_path=self.db_path,
            categories=("story",),
        )
        if random_story is None:
            self.fail("No random story was available")

        connection = sqlite3.connect(self.db_path)
        try:
            for topic_key, _ in (matching_story, random_story):
                row = connection.execute(
                    "SELECT category FROM dhamma_teachings WHERE topic_key = ?",
                    (topic_key,),
                ).fetchone()
                self.assertEqual(row[0], "story")
        finally:
            connection.close()

    def test_seeded_thai_stories_omit_khrap_but_overview_keeps_it(self):
        connection = sqlite3.connect(self.db_path)
        try:
            stories = connection.execute(
                """
                SELECT content FROM dhamma_teachings
                WHERE lang = 'th' AND category = 'story'
                """
            ).fetchall()
            overview = connection.execute(
                """
                SELECT content FROM dhamma_teachings
                WHERE lang = 'th' AND category = 'overview'
                """
            ).fetchone()
        finally:
            connection.close()

        self.assertTrue(stories)
        self.assertTrue(all("ครับ" not in content for (content,) in stories))
        self.assertIsNotNone(overview)
        self.assertIn("ครับ", overview[0])

    def test_corrected_summary_keywords_and_existing_database_migration(self):
        connection = sqlite3.connect(self.db_path)
        try:
            connection.execute(
                """
                UPDATE dhamma_teachings
                SET keywords = keywords || ',สอนคำธรรมะหน่อย,สอนคำมากหน่อย'
                WHERE lang = 'th' AND topic_key = 'project_summary'
                """
            )
            connection.commit()
        finally:
            connection.close()

        init_db(self.db_path)

        result = search_dhamma("ช่วยสอนธรรมะหน่อย", db_path=self.db_path)
        if result is None:
            self.fail("Corrected summary keyword was not matched")
        self.assertEqual(result[0], "project_summary")
        self.assertIsNone(search_dhamma("สอนคำมากหน่อย", db_path=self.db_path))
        self.assertIsNone(search_dhamma("สอนคำธรรมะหน่อย", db_path=self.db_path))

    def test_teaching_lookup_playlist_and_interaction_logging(self):
        summary = get_teaching_by_key("project_summary", lang="th", db_path=self.db_path)
        self.assertIsNotNone(summary)
        self.assertIn("คุณตาคุณยาย", summary or "")
        title = get_teaching_title_by_key("teaching_guide_1", lang="th", db_path=self.db_path)
        self.assertIsNotNone(title)
        teachings = get_teachings_by_category(
            lang="th",
            categories=("teaching_guide", "story", "doctrine"),
            db_path=self.db_path,
        )
        self.assertIn(
            (title, get_teaching_by_key("teaching_guide_1", db_path=self.db_path)),
            teachings,
        )

        playlist = get_playlist_by_category(
            lang="th",
            categories=("overview", "teaching_guide", "story"),
            db_path=self.db_path,
        )
        self.assertGreaterEqual(len(playlist), 7)

        upsert_teaching(
            lang="th",
            topic_key="four_noble_truths_story",
            title="เรื่องเล่าอริยสัจ 4",
            content="กาลครั้งหนึ่งมีนักเดินทางผู้หลงทางในป่าใหญ่ จนได้พบกับแพทย์ผู้รักษาใจด้วยอริยสัจ 4 คือ ทุกข์ สมุทัย นิโรธ มรรคครับ",
            category="story",
            keywords="อริยสัจ 4,อริยสัจสี่,ทุกข์ สมุทัย นิโรธ มรรค",
            sort_order=14,
            db_path=self.db_path,
        )
        hit = search_dhamma("ขอฟังเรื่องอริยสัจสี่หน่อย", lang="th", db_path=self.db_path)
        if hit is None:
            self.fail("Story for the Four Noble Truths was not found")
        self.assertEqual(hit[0], "four_noble_truths_story")

        log_dhamma_interaction(
            source="web_remote",
            lang="th",
            model="db:four_noble_truths_story",
            question="ขอฟังเรื่องอริยสัจสี่หน่อย",
            answer=hit[1],
            matched_topic="four_noble_truths_story",
            db_path=self.db_path,
        )
        logs = get_recent_interactions(limit=5, db_path=self.db_path)
        self.assertEqual(len(logs), 1)
        self.assertEqual(logs[0]["matched_topic"], "four_noble_truths_story")

    def test_english_search_and_thai_transcript_normalization(self):
        en_hit = search_dhamma("tell me a love story", lang="en", db_path=self.db_path)
        if en_hit is None:
            self.fail("English Dhamma love story was not found")
        self.assertEqual(en_hit[0], "teaching_guide_1")
        self.assertGreater(len(en_hit[1]), 1200)

        self.assertEqual(normalize_thai_transcript("สิล ห้า คืออะไร"), "ศีล 5 คืออะไร")
        self.assertEqual(normalize_thai_transcript("ศีลห้า"), "ศีล 5")
        self.assertEqual(normalize_thai_transcript("สอนคำธรรมะหน่อย"), "สอนธรรมะหน่อย")


if __name__ == "__main__":
    unittest.main()
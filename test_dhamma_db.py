import sqlite3
import tempfile
import unittest
from pathlib import Path

from dhamma_db import (
    get_playlist_by_category,
    get_recent_interactions,
    get_teaching_by_key,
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

    def test_counted_doctrine_matches_without_count_suffix(self):
        cases = (
            ("อิทธิบาทมีอะไรบ้าง", "iddhipada_four"),
            ("ศีล", "five_precepts"),
            ("พรหมวิหาร", "brahmavihara_four"),
        )
        for question, expected_topic in cases:
            with self.subTest(question=question):
                result = search_dhamma(question, db_path=self.db_path)
                if result is None:
                    self.fail(f"No teaching found for {question!r}")
                self.assertEqual(result[0], expected_topic)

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
        self.assertIn("สติ", summary or "")

        playlist = get_playlist_by_category(
            lang="th",
            categories=("overview", "teaching_guide"),
            limit=2,
            db_path=self.db_path,
        )
        self.assertEqual(len(playlist), 2)

        upsert_teaching(
            lang="th",
            topic_key="four_noble_truths",
            title="อริยสัจ 4",
            content="อริยสัจ 4 คือ ทุกข์ สมุทัย นิโรธ มรรคครับ",
            category="doctrine",
            keywords="อริยสัจ 4,อริยสัจสี่,ทุกข์ สมุทัย นิโรธ มรรค",
            sort_order=14,
            db_path=self.db_path,
        )
        hit = search_dhamma("ขอฟังเรื่องอริยสัจสี่หน่อย", lang="th", db_path=self.db_path)
        if hit is None:
            self.fail("Teaching for the Four Noble Truths was not found")
        self.assertEqual(hit[0], "four_noble_truths")

        log_dhamma_interaction(
            source="web_remote",
            lang="th",
            model="db:four_noble_truths",
            question="ขอฟังเรื่องอริยสัจสี่หน่อย",
            answer=hit[1],
            matched_topic="four_noble_truths",
            db_path=self.db_path,
        )
        logs = get_recent_interactions(limit=5, db_path=self.db_path)
        self.assertEqual(len(logs), 1)
        self.assertEqual(logs[0]["matched_topic"], "four_noble_truths")

    def test_english_search_and_thai_transcript_normalization(self):
        en_hit = search_dhamma("tell me about the noble eightfold path", lang="en", db_path=self.db_path)
        if en_hit is None:
            self.fail("English teaching for the Noble Eightfold Path was not found")
        self.assertEqual(en_hit[0], "eightfold_path")

        self.assertEqual(normalize_thai_transcript("สิล ห้า คืออะไร"), "ศีล 5 คืออะไร")
        self.assertEqual(normalize_thai_transcript("สอนคำธรรมะหน่อย"), "สอนธรรมะหน่อย")


if __name__ == "__main__":
    unittest.main()
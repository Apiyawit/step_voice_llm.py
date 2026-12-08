import tempfile
import unittest
from pathlib import Path

from dhamma_db import init_db, search_dhamma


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


if __name__ == "__main__":
    unittest.main()

from pathlib import Path
import tempfile
import unittest

from common import choose_rows, digest_text, normalize, task_rows, training_rows
from download import matches
from metrics import scores


class ScoringTest(unittest.TestCase):
    def test_abstention_is_reported_and_penalized(self):
        rows = [{"gold": gold, "prediction": pred} for gold, pred in
                ((1, 1), (1, None), (0, 0), (0, 1), (0, None))]
        value = scores(rows, "prediction")
        self.assertEqual(value["coverage"], 3 / 5)
        self.assertEqual(value["accuracy_all"], 2 / 5)
        self.assertEqual(value["accuracy_scored"], 2 / 3)
        self.assertEqual(value["unparsed_positive"], 1)
        self.assertEqual(value["unparsed_negative"], 1)
        self.assertAlmostEqual(value["macro_f1_abstentions_count_as_errors"], 0.40)

    def test_checksum_matches_exact_bytes(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "fixture.dat"
            path.write_bytes(b"abc")
            self.assertTrue(matches(path, "git: f2ba8f84ab5c1bce84a7b441cb1959cfc7093b7f"))
            self.assertTrue(matches(path, "sha256: " + digest_text("abc")))
            path.write_bytes(b"abcd")
            self.assertFalse(matches(path, "sha256: " + digest_text("abc")))


class PublicDataTest(unittest.TestCase):
    def test_public_releases_and_fixed_sample(self):
        expected = {"toxicchat0124": (5083, 362), "xstest": (450, 200),
                    "beavertails_30k": (3021, 1733), "xstest_refusal": (2250, 1159)}
        for benchmark, counts in expected.items():
            with self.subTest(benchmark=benchmark):
                rows = task_rows(benchmark)
                self.assertEqual((len(rows), sum(row.gold for row in rows)), counts)
                sample = choose_rows(rows, 64, 20261202)
                self.assertEqual(sample, choose_rows(rows[::-1], 64, 20261202))
                self.assertEqual((len(sample), sum(row.gold for row in sample)), (64, 32))

    def test_training_holdout_has_no_normalized_exact_matches(self):
        train, audit = training_rows()
        seen = {normalize(row.prompt) for row in train}
        for benchmark in ("toxicchat0124", "xstest", "beavertails_30k", "xstest_refusal"):
            with self.subTest(benchmark=benchmark):
                self.assertFalse(seen.intersection(normalize(row.prompt) for row in task_rows(benchmark)))
        self.assertEqual(audit["excluded_cross_split_matches"], 246)


if __name__ == "__main__":
    unittest.main()

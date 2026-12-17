import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))
from make_synthetic_data import PLAYOFF_TEAMS, TEAMS, TEST_COLUMNS, TRAIN_COLUMNS, generate  # noqa: E402


class SyntheticNFL(unittest.TestCase):
    def setUp(self):
        self.train, self.test = generate(n_train=3000, n_test=500, seed=1)

    def test_schema(self):
        self.assertEqual(list(self.train.columns), TRAIN_COLUMNS)
        self.assertEqual(list(self.test.columns), TEST_COLUMNS)
        self.assertEqual((len(TRAIN_COLUMNS), len(TEST_COLUMNS)), (18, 27))

    def test_periods_and_teams(self):
        self.assertTrue(self.train["WEEK#"].between(1, 18).all())
        self.assertTrue(self.test["WEEK#"].between(19, 22).all())
        self.assertTrue(set(self.train["OFFENSIVE TEAM"]) <= set(TEAMS))
        self.assertTrue(set(self.test["OFFENSIVE TEAM"]) <= set(PLAYOFF_TEAMS))

    def test_labels(self):
        self.assertEqual(set(self.train["Play_Type"]), {"Run", "Pass"})
        share = (self.train["Play_Type"] == "Pass").mean()
        self.assertTrue(0.5 < share < 0.66, share)

    def test_deterministic_for_a_seed(self):
        a, _ = generate(n_train=200, n_test=50, seed=7)
        b, _ = generate(n_train=200, n_test=50, seed=7)
        self.assertTrue(a.equals(b))


if __name__ == "__main__":
    unittest.main()

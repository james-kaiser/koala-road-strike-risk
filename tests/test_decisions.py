import unittest
from itertools import combinations

import numpy as np
import pandas as pd

from demo import synthetic_network
from src.select_actions import solve
from src.validate_risk import capture_at_k


class DecisionTests(unittest.TestCase):
    def test_optimum_matches_exhaustive_search(self):
        offers = pd.DataFrame(
            [(1, "A", 4, 7), (1, "B", 6, 8), (2, "A", 3, 5), (3, "A", 2, 4)],
            columns=["idx", "package", "cost", "benefit"],
        )
        for budget in range(16):
            feasible = [
                sum(row.benefit for row in subset)
                for n in range(len(offers) + 1)
                for subset in combinations(offers.itertuples(), n)
                if len({row.idx for row in subset}) == n
                and sum(row.cost for row in subset) <= budget
            ]
            chosen = solve(offers, budget)
            self.assertTrue(chosen.idx.is_unique)
            self.assertLessEqual(chosen.cost.sum(), budget)
            self.assertEqual(chosen.benefit.sum(), max(feasible))

    def test_no_reports_is_undefined(self):
        self.assertTrue(np.isnan(capture_at_k([1, 2], [0, 0], 1)))

    def test_bad_score(self):
        with self.assertRaises(ValueError):
            capture_at_k([1, np.nan], [0, 2], 1)

    def test_demo_repeats(self):
        counts, blocks = synthetic_network()
        again, groups = synthetic_network()
        pd.testing.assert_frame_equal(counts, again)
        np.testing.assert_array_equal(blocks, groups)

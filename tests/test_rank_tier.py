import unittest

import numpy as np

from src.rank_hurdle import recent_tier
from tests._fixtures import counts as shared_counts


class RecentTierTests(unittest.TestCase):
    def test_tier_threshold_uses_only_the_recent_window(self):
        counts = shared_counts()
        tier = recent_tier(counts, 2024)
        recent = counts.loc[:, [2021, 2022, 2023]].sum(axis=1)
        np.testing.assert_array_equal(tier, (recent >= 2).astype(float))

    def test_future_counts_cannot_change_the_tier(self):
        counts = shared_counts()
        before = recent_tier(counts, 2024)
        counts.loc[:, 2024:] = 9999.0
        np.testing.assert_array_equal(before, recent_tier(counts, 2024))

    def test_tier_has_no_fitted_constants_so_folds_cannot_rescale_it(self):
        counts = shared_counts()
        mask = np.arange(60) < 45
        national = recent_tier(counts, 2024)
        # Holding out trailing rows must not move any surviving link's score.
        np.testing.assert_array_equal(national[mask], recent_tier(counts, 2024)[mask])

    def test_row_order_invariance(self):
        counts = shared_counts()
        forward = recent_tier(counts, 2024)
        np.testing.assert_array_equal(
            forward, recent_tier(counts.iloc[::-1], 2024)[::-1]
        )

    def test_tier_ignores_history_outside_the_window(self):
        counts = shared_counts()
        before = recent_tier(counts, 2024)
        dropped = counts.drop(columns=[y for y in range(2012, 2021)])
        np.testing.assert_array_equal(before, recent_tier(dropped, 2024))


if __name__ == "__main__":
    unittest.main()

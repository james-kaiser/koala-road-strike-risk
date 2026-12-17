import unittest

import numpy as np

from src.rank_hurdle import predict
from tests._fixtures import counts as shared_counts


class HurdleForecastTests(unittest.TestCase):
    def test_cutoff_and_future_counts_cannot_change_fit_or_prediction(self):
        counts = shared_counts()
        before, details = predict(counts, 2024)
        counts.loc[:, 2024:] = 9999.0
        after, changed_details = predict(counts, 2024)
        np.testing.assert_array_equal(before, after)
        self.assertEqual(details, changed_details)
        self.assertEqual(details["last_training_target_year"], 2023)
        self.assertEqual(details["training_origins"], [2019, 2020, 2021, 2022])
        self.assertEqual(details["depth"], 1)

    def test_held_blocks_do_not_fit_severity_or_threshold(self):
        counts = shared_counts()
        mask = np.arange(60) < 45
        before, details = predict(counts, 2024, train_mask=mask)
        counts.loc[45:, 2012:2023] = 999.0
        after, after_details = predict(counts, 2024, train_mask=mask)
        np.testing.assert_array_equal(before[mask], after[mask])
        self.assertEqual(details, after_details)

    def test_no_positive_training_targets_and_row_order(self):
        zeros = shared_counts() * 0
        result, _ = predict(zeros, 2024)
        np.testing.assert_array_equal(result, np.zeros(60))
        counts = shared_counts()
        before, _ = predict(counts, 2024)
        reversed_result, _ = predict(counts.iloc[::-1], 2024)
        np.testing.assert_array_equal(before, reversed_result[::-1])

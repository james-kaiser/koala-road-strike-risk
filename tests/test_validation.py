import unittest

import numpy as np

from src.validate_risk import block_bootstrap_delta, capture_at_k


class ValidationMetricTests(unittest.TestCase):
    def test_boundary_ties_are_neutral(self):
        # One of two tied links enters top-2, so each contributes half its count.
        y = np.array([4.0, 2.0, 6.0, 8.0])
        score = np.array([3.0, 2.0, 2.0, 1.0])
        self.assertAlmostEqual(
            capture_at_k(score, y, 2), (4.0 + 0.5 * (2.0 + 6.0)) / y.sum()
        )

    def test_capture_is_invariant_to_row_permutation(self):
        y = np.array([4.0, 2.0, 6.0, 8.0, 1.0])
        score = np.array([3.0, 2.0, 2.0, 1.0, 2.0])
        order = np.array([4, 2, 0, 3, 1])
        self.assertAlmostEqual(
            capture_at_k(score, y, 3), capture_at_k(score[order], y[order], 3)
        )

    def test_paired_block_bootstrap_is_reproducible_and_zero_for_identical_scores(self):
        y = np.array([1.0, 0.0, 2.0, 0.0, 1.0, 3.0])
        score = np.array([3.0, 2.0, 2.0, 1.0, 1.0, 0.0])
        blocks = np.array(["a", "a", "b", "b", "c", "c"])
        first = block_bootstrap_delta(y, score, score, blocks, k=2, draws=100)
        second = block_bootstrap_delta(y, score, score, blocks, k=2, draws=100)
        self.assertEqual(first, second)
        self.assertEqual(first, (0.0, 0.0, 0.0))


if __name__ == "__main__":
    unittest.main()

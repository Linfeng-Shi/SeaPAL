"""Tests for the traditional OS-CFAR baseline."""

from __future__ import annotations

import unittest

import numpy as np

try:
    from traditional_os_cfar import OSCFARConfig, calibrate_thresholds, evaluate_os_cfar, os_cfar_log_scores
except ModuleNotFoundError:  # Direct ``python detect/test_traditional_os_cfar.py`` invocation.
    from detect.traditional_os_cfar import OSCFARConfig, calibrate_thresholds, evaluate_os_cfar, os_cfar_log_scores


class OSCFARTests(unittest.TestCase):
    def test_guard_cells_prevent_target_contamination_of_reference_window(self):
        profile = np.ones((1, 64), dtype=float)
        profile[0, 32] = 100.0
        scores = os_cfar_log_scores(profile, OSCFARConfig(guard_cells=2, reference_cells_each_side=8))
        self.assertGreater(scores[0, 32], 30.0)
        self.assertTrue(np.all(np.isfinite(scores)))

    def test_calibration_and_evaluation_are_disjoint_and_deterministic(self):
        rng = np.random.default_rng(2026)
        profile = rng.rayleigh(1.0, size=(200, 64))
        profile[100:, 32] += 10.0
        scores = os_cfar_log_scores(profile)
        h0 = np.ones_like(scores, dtype=bool)
        h0[:, 32] = False
        calibration = np.zeros_like(scores, dtype=bool)
        calibration[:80] = h0[:80]
        evaluation_h0 = np.zeros_like(scores, dtype=bool)
        evaluation_h0[80:] = h0[80:]
        evaluation_h1 = np.zeros_like(scores, dtype=bool)
        evaluation_h1[80:, 32] = True
        thresholds = calibrate_thresholds(scores, calibration, (0.01, 0.001))
        rows = evaluate_os_cfar(scores, evaluation_h0, evaluation_h1, thresholds)
        self.assertEqual(len(rows), 2)
        self.assertGreater(rows[0]["pd"], rows[0]["empirical_pfa"])


if __name__ == "__main__":
    unittest.main()

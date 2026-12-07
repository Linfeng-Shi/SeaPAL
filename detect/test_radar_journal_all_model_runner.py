"""Focused checks for the restored old Task-5 SDRDSP detection protocol."""

from __future__ import annotations

import unittest

import numpy as np

import radar_journal_all_model_runner as runner


class RestoredTask5ProtocolTests(unittest.TestCase):
    def test_legacy_task5_os_cfar_geometry_is_fixed(self):
        config = runner.LEGACY_TASK5_OS_CFAR_CONFIG
        self.assertEqual(config.guard_cells, 14)
        self.assertEqual(config.reference_cells_each_side, 24)
        self.assertEqual(config.order_quantile, 0.625)

    def test_complete_table_validation_rejects_missing_methods(self):
        with self.assertRaises(RuntimeError):
            runner._validate_complete_method_table([], "radar_journal_cross_sea_state_ss45")

    def test_reference_coordinates_use_stride_10_and_512_step_window(self):
        bin_ids, positions = runner._reference_coordinates(131072, 24)
        self.assertEqual(runner.DETECTION_STRIDE, 10)
        self.assertEqual(positions.size, 24 * 13050)
        np.testing.assert_array_equal(bin_ids[:13050], np.zeros(13050, dtype=np.int16))
        np.testing.assert_array_equal(positions[:3], np.asarray([64, 74, 84]))
        self.assertEqual(int(positions[13049]), 130554)

    def test_runtime_batching_uses_verified_model_specific_sizes(self):
        self.assertEqual(runner._runtime_batch_size("AR", 256), 4096)
        self.assertEqual(runner._runtime_batch_size("LSTM", 256), 1024)
        self.assertEqual(runner._runtime_batch_size("S2IPLLM", 256), 1024)
        self.assertEqual(runner._runtime_batch_size("Autoformer", 256), 256)

    def test_expected_ss5_old_protocol_partition_counts(self):
        bin_ids, positions = runner._reference_coordinates(131072, 24)
        bins = np.arange(24)
        cutoff = int(131072 * runner.CALIBRATION_FRACTION)
        calibration = (positions < cutoff) & np.isin(bins[bin_ids], bins[:11])
        evaluation_h0 = (positions >= cutoff) & np.isin(bins[bin_ids], bins[:11])
        evaluation_h1 = (positions >= cutoff) & np.isin(bins[bin_ids], bins[11:])
        self.assertEqual(int(calibration.sum()), 11 * 2615)
        self.assertEqual(int(evaluation_h0.sum()), 11 * 10435)
        self.assertEqual(int(evaluation_h1.sum()), 13 * 10435)

    def test_three_pfa_rows_and_per_source_aggregation(self):
        arrays = {
            "raw": np.ones((700, 2), dtype=np.float32),
            "bins": np.asarray([10, 20], dtype=np.int16),
            "target_bins": np.asarray([20], dtype=np.int16),
        }
        bin_ids, positions = runner._reference_coordinates(700, 2)
        scores = np.where(bin_ids == 0, np.linspace(-1.0, 0.0, bin_ids.size), 1.0)
        old_repetitions = runner.BOOTSTRAP_REPETITIONS
        runner.BOOTSTRAP_REPETITIONS = 0
        try:
            first = runner._evaluate_source_scores(scores, bin_ids, positions, arrays, 2026)
            second = runner._evaluate_source_scores(scores + 0.1, bin_ids, positions, arrays, 2027)
            aggregate = runner._aggregate_source_rows(first + second, {"condition": "test"}, 2026)
        finally:
            runner.BOOTSTRAP_REPETITIONS = old_repetitions
        self.assertEqual(tuple(row["requested_pfa"] for row in first), runner.PFA_VALUES)
        self.assertEqual(tuple(row["requested_pfa"] for row in aggregate), runner.PFA_VALUES)
        self.assertTrue(all(row["num_files"] == 2 for row in aggregate))
        self.assertTrue(all(row["threshold"] is None for row in aggregate))

    def test_target_exemplar_coordinates_are_h0_and_before_evaluation_cut(self):
        arrays = {
            "clean": np.ones((1000, 3), dtype=np.float32),
            "bins": np.asarray([10, 20, 30], dtype=np.int16),
            "target_bins": np.asarray([30], dtype=np.int16),
        }
        states, bins, starts, groups = runner._target_exemplar_coordinates(
            {5: arrays}, [5], bank_size=8, seq_len=64, pred_len=64
        )
        self.assertEqual(states.size, 8)
        self.assertTrue(np.all(states == 5))
        self.assertTrue(np.all(np.isin(bins, [0, 1])))
        self.assertTrue(np.all(starts + 64 + 64 <= 200))
        self.assertEqual(np.unique(groups).size, 2)


if __name__ == "__main__":
    unittest.main()

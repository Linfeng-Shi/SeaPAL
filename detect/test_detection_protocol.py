"""Focused tests for thresholding, label isolation, and dependent-data intervals."""

from __future__ import annotations

import unittest
from types import SimpleNamespace

import numpy as np
import torch

from detection_protocol import (
    aggregate_file_metrics,
    conformal_upper_threshold,
    evaluate_file_scores,
    moving_block_bootstrap_ci,
)
from radar_detection_runner import infer_cache_file


class DetectionProtocolTests(unittest.TestCase):
    def test_conformal_threshold_uses_conservative_rank(self):
        threshold, rank = conformal_upper_threshold(np.arange(100, dtype=float), 0.05)
        self.assertEqual(rank, 96)
        self.assertEqual(threshold, 95.0)
        self.assertLessEqual(np.mean(np.arange(100) > threshold), 0.05)

    def test_impossible_finite_sample_pfa_returns_infinity(self):
        threshold, rank = conformal_upper_threshold(np.arange(9, dtype=float), 0.01)
        self.assertEqual(rank, 10)
        self.assertTrue(np.isinf(threshold))

    def test_official_affected_bins_are_excluded_from_h0(self):
        bins = np.asarray([0, 1, 2, 3], dtype=np.int16)
        starts = np.arange(20, dtype=np.int64)
        bin_ids = np.repeat(np.arange(4), starts.size)
        times = np.tile(starts, 4)[None, :]
        scores = np.zeros((1, bin_ids.size), dtype=np.float32)
        scores[0, bin_ids == 2] = 100.0
        scores[0, bin_ids == 1] = 10.0
        rows = evaluate_file_scores(
            scores=scores,
            horizons=(0,),
            bin_ids=bin_ids,
            target_times=times,
            bins=bins,
            primary_bins=np.asarray([1]),
            affected_bins=np.asarray([1, 2]),
            calibration_cut=10,
            pfa_values=(0.1,),
            bootstrap_repetitions=20,
            block_length=3,
            seed=7,
        )
        self.assertEqual(rows[0]["calibration_count"], 20)
        self.assertEqual(rows[0]["h0_count"], 20)
        self.assertEqual(rows[0]["h1_count"], 10)
        self.assertEqual(rows[0]["false_alarms"], 0)
        self.assertEqual(rows[0]["detections"], 10)

    def test_bootstrap_and_aggregate_are_deterministic(self):
        series = np.asarray([0.0, 0.0, 1.0, 1.0] * 20)
        self.assertEqual(
            moving_block_bootstrap_ci(series, 100, 4, 2026),
            moving_block_bootstrap_ci(series, 100, 4, 2026),
        )
        rows = []
        for index, pd_value in enumerate((0.2, 0.4, 0.6)):
            rows.append(
                {
                    "horizon_index": 0,
                    "requested_pfa": 0.01,
                    "pd": pd_value,
                    "empirical_pfa": 0.01,
                    "h0_count": 100,
                    "false_alarms": 1,
                    "h1_count": 100,
                    "detections": int(pd_value * 100),
                    "roc_auc": 0.8 + index * 0.01,
                    "partial_auc_fpr_0_01": 0.7,
                }
            )
        first = aggregate_file_metrics(rows, 100, 2026)
        second = aggregate_file_metrics(rows, 100, 2026)
        self.assertEqual(first, second)
        self.assertAlmostEqual(first[0]["macro_pd"], 0.4)

    def test_inference_preserves_variable_range_bin_sequences(self):
        class LastValueModel(torch.nn.Module):
            def forward(self, batch_x, batch_x_mark, dec_inp, batch_y_mark):
                del batch_x_mark, batch_y_mark
                return batch_x[:, -1:, :].expand(-1, dec_inp.shape[1], -1)

        lengths = np.asarray([590, 593], dtype=np.int64)
        offsets = np.asarray([0, lengths[0], lengths.sum()], dtype=np.int64)
        clean = np.linspace(1.0, 2.0, int(lengths.sum()), dtype=np.float32)
        arrays = {
            "clean": clean,
            "raw": clean + 0.1,
            "sweeps": np.concatenate([np.arange(lengths[0]), np.arange(lengths[1])]).astype(np.int64),
            "bins": np.asarray([0, 1], dtype=np.int16),
            "offsets": offsets,
        }
        args = SimpleNamespace(
            seq_len=64,
            label_len=64,
            pred_len=512,
            predict_stride=10,
            use_prediction_as_input=0,
            features="S",
            output_attention=False,
            c_out=1,
        )
        scores, bin_ids, times, positions, epsilon = infer_cache_file(
            LastValueModel(),
            args,
            arrays,
            {"data_min": 1.0, "data_range": 1.0},
            (0, 511),
            4,
            torch.device("cpu"),
        )
        self.assertEqual(scores.shape, (2, 4))
        self.assertEqual(bin_ids.tolist(), [0, 0, 1, 1])
        self.assertEqual(positions[:, -1].tolist(), [74, 585])
        self.assertEqual(times.shape, scores.shape)
        self.assertGreater(epsilon, 0.0)


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, Mapping

import numpy as np
import torch

try:
    from .losses import rician_amplitude_nll
except ImportError:
    from losses import rician_amplitude_nll


class MetricTracker:
    def __init__(self) -> None:
        self.sums: Dict[str, float] = {}
        self.count = 0

    def update(self, metrics: Mapping[str, torch.Tensor], batch_size: int) -> None:
        for name, value in metrics.items():
            self.sums[name] = self.sums.get(name, 0.0) + float(value.detach().cpu()) * batch_size
        self.count += int(batch_size)

    def compute(self) -> Dict[str, float]:
        return {name: value / max(self.count, 1) for name, value in self.sums.items()}


def _acf(values: np.ndarray, lags: tuple[int, ...]) -> np.ndarray:
    centered = values - values.mean(axis=1, keepdims=True)
    variance = np.mean(centered * centered, axis=1)
    result = []
    for lag in lags:
        covariance = np.mean(centered[:, :-lag] * centered[:, lag:], axis=1)
        result.append(covariance / np.maximum(variance, 1e-12))
    return np.stack(result, axis=1)


class ForecastMetrics:
    """Window-level metrics; these are not mixed with the baseline's cross-file horizon curves."""

    def __init__(self) -> None:
        self.sse = 0.0
        self.sae = 0.0
        self.count = 0
        self.path_count = 0
        self.segment_sse = np.zeros(4, dtype=np.float64)
        self.segment_count = np.zeros(4, dtype=np.int64)
        self.horizons = (0, 7, 15, 31, 47, 63)
        self.horizon_sse = {index: 0.0 for index in self.horizons}
        self.horizon_count = {index: 0 for index in self.horizons}
        self.pearson_sum = 0.0
        self.peak_mae_sum = 0.0
        self.acf_mae_sum = 0.0
        self.psd_js_sum = 0.0
        self.spectral_db_mae_sum = 0.0
        self.quantile_error = np.zeros(4, dtype=np.float64)
        self.rice_nll_sum = 0.0
        self.speckle_value_count = 0
        self.speckle_ratio_square_sum = 0.0
        self.speckle_terminal_error_sum = 0.0
        self.speckle_predictable_power_sum = 0.0

    @torch.no_grad()
    def update(self, outputs: Mapping[str, torch.Tensor], target: torch.Tensor) -> None:
        prediction = outputs["prediction_dataset"].float()
        target = target.float()
        error = prediction - target
        if "speckle_amplitude_ratio" in outputs:
            self.rice_nll_sum += float(rician_amplitude_nll(dict(outputs), target).cpu()) * target.numel()
            speckle_ratio = outputs["speckle_amplitude_ratio"].float()
            self.speckle_ratio_square_sum += float((speckle_ratio - 1.0).square().sum().cpu())
            self.speckle_value_count += speckle_ratio.numel()
            self.speckle_terminal_error_sum += float((speckle_ratio[:, -1] - 1.0).abs().sum().cpu())
            self.speckle_predictable_power_sum += float(
                outputs["speckle_predictable_power_fraction"][:, :16].mean(dim=1).sum().cpu()
            )
        self.sse += float(error.square().sum().cpu())
        self.sae += float(error.abs().sum().cpu())
        self.count += target.numel()
        boundaries = ((0, 16), (16, 32), (32, 48), (48, 64))
        for index, (start, end) in enumerate(boundaries):
            self.segment_sse[index] += float(error[:, start:end].square().sum().cpu())
            self.segment_count[index] += error[:, start:end].numel()
        for horizon in self.horizons:
            self.horizon_sse[horizon] += float(error[:, horizon].square().sum().cpu())
            self.horizon_count[horizon] += target.shape[0]

        prediction_np = prediction.detach().cpu().numpy().astype(np.float64)
        target_np = target.detach().cpu().numpy().astype(np.float64)
        prediction_centered = prediction_np - prediction_np.mean(axis=1, keepdims=True)
        target_centered = target_np - target_np.mean(axis=1, keepdims=True)
        correlation = np.mean(prediction_centered * target_centered, axis=1) / np.maximum(
            prediction_centered.std(axis=1) * target_centered.std(axis=1), 1e-12
        )
        self.pearson_sum += float(np.nan_to_num(correlation).sum())
        self.peak_mae_sum += float(np.abs(prediction_np.max(axis=1) - target_np.max(axis=1)).sum())
        self.acf_mae_sum += float(
            np.abs(_acf(prediction_np, (1, 2, 4, 8, 16, 32)) - _acf(target_np, (1, 2, 4, 8, 16, 32)))
            .mean(axis=1)
            .sum()
        )

        prediction_psd = np.abs(np.fft.rfft(prediction_centered, axis=1)) ** 2
        target_psd = np.abs(np.fft.rfft(target_centered, axis=1)) ** 2
        prediction_psd /= np.maximum(prediction_psd.sum(axis=1, keepdims=True), 1e-12)
        target_psd /= np.maximum(target_psd.sum(axis=1, keepdims=True), 1e-12)
        midpoint = 0.5 * (prediction_psd + target_psd)
        divergence = 0.5 * (
            np.sum(
                prediction_psd
                * np.log(np.maximum(prediction_psd / np.maximum(midpoint, 1e-12), 1e-12)),
                axis=1,
            )
            + np.sum(
                target_psd * np.log(np.maximum(target_psd / np.maximum(midpoint, 1e-12), 1e-12)),
                axis=1,
            )
        )
        self.psd_js_sum += float(divergence.sum())
        prediction_db = 10.0 * np.log10(np.maximum(prediction_psd, 1e-12))
        target_db = 10.0 * np.log10(np.maximum(target_psd, 1e-12))
        self.spectral_db_mae_sum += float(np.mean(np.abs(prediction_db - target_db), axis=1).sum())

        probabilities = (0.50, 0.90, 0.95, 0.99)
        prediction_quantile = np.quantile(prediction_np, probabilities, axis=1).T
        target_quantile = np.quantile(target_np, probabilities, axis=1).T
        denominator = np.maximum(
            np.abs(target_quantile), np.mean(np.abs(target_np), axis=1, keepdims=True) * 1e-3
        )
        self.quantile_error += np.sum(np.abs(prediction_quantile - target_quantile) / denominator, axis=0)
        self.path_count += target.shape[0]

    def finalize(self) -> Dict[str, object]:
        mse = self.sse / max(self.count, 1)
        result: Dict[str, object] = {
            "normalized_mse": mse,
            "normalized_mae": self.sae / max(self.count, 1),
            "normalized_rmse": math.sqrt(mse),
            "window_pearson": self.pearson_sum / max(self.path_count, 1),
            "window_peak_mae": self.peak_mae_sum / max(self.path_count, 1),
            "window_acf_mae": self.acf_mae_sum / max(self.path_count, 1),
            "window_psd_js_divergence": self.psd_js_sum / max(self.path_count, 1),
            "window_spectral_mae_db": self.spectral_db_mae_sum / max(self.path_count, 1),
            "window_quantile_relative_error": {
                name: float(value / max(self.path_count, 1))
                for name, value in zip(("q50", "q90", "q95", "q99"), self.quantile_error)
            },
            "structure_metric_scope": (
                "within each 64-step forecast window; do not compare with LSTM cross-file horizon Pearson"
            ),
        }
        if self.speckle_value_count:
            result.update(
                {
                    "diagnostic_rice_amplitude_nll": self.rice_nll_sum / max(self.count, 1),
                    "speckle_ratio_rms": math.sqrt(
                        self.speckle_ratio_square_sum / self.speckle_value_count
                    ),
                    "speckle_ratio_terminal_abs_error": self.speckle_terminal_error_sum / max(self.path_count, 1),
                    "speckle_predictable_power_fraction_1_16": (
                        self.speckle_predictable_power_sum / max(self.path_count, 1)
                    ),
                }
            )
        for index, name in enumerate(("1_16", "17_32", "33_48", "49_64")):
            result[f"normalized_mse_{name}"] = float(
                self.segment_sse[index] / max(self.segment_count[index], 1)
            )
        result["horizon_mse"] = {
            str(index): self.horizon_sse[index] / max(self.horizon_count[index], 1)
            for index in self.horizons
        }
        return result


def write_json(path: Path, payload: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)

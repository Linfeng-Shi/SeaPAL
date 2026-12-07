"""Traditional ordered-statistic CFAR baseline for sea-clutter range profiles.

The detector itself never receives target-bin metadata. Masks are accepted only
by the evaluation/calibration helpers, where they define the held-out protocol.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
from sklearn.metrics import roc_auc_score


@dataclass(frozen=True)
class OSCFARConfig:
    """Fixed sliding-window parameters used for every dataset and model task."""

    # RadarJournal target clusters span roughly 14 range cells; the guard
    # width covers that full expected cluster.
    guard_cells: int = 16
    reference_cells_each_side: int = 16
    order_quantile: float = 0.75
    power_floor: float = 1e-12

    def __post_init__(self) -> None:
        if self.guard_cells < 0:
            raise ValueError("guard_cells must be non-negative")
        if self.reference_cells_each_side < 1:
            raise ValueError("reference_cells_each_side must be positive")
        if not 0.0 < self.order_quantile < 1.0:
            raise ValueError("order_quantile must be in (0, 1)")
        if self.power_floor <= 0.0:
            raise ValueError("power_floor must be positive")


def _as_power(amplitude_or_power: np.ndarray, power_floor: float) -> np.ndarray:
    values = np.asarray(amplitude_or_power, dtype=np.float64)
    if values.ndim not in (1, 2):
        raise ValueError(f"Expected a [range] or [time, range] profile, got {values.shape}")
    if not np.all(np.isfinite(values)):
        raise ValueError("OS-CFAR input contains non-finite values")
    # RadarJournal and IPIX expose amplitude. Squaring is monotonic, so the
    # detector remains equivalent to a power-domain CFAR implementation.
    power = np.square(np.maximum(values, 0.0))
    return np.maximum(power, float(power_floor))


def os_cfar_log_scores_for_cuts(
    amplitude: np.ndarray,
    cut_indices: Iterable[int],
    config: OSCFARConfig = OSCFARConfig(),
) -> np.ndarray:
    """Return one-sided CUT-to-ordered-clutter ratios in dB.

    The input is ``[time, range]`` or ``[range]`` amplitude. Reference cells
    are taken on both sides of each CUT after guard cells. The selected order
    statistic is the fixed ``order_quantile`` of the available references.
    Edge CUTs use the available one-sided references; no circular padding is
    introduced.
    """

    power = _as_power(amplitude, config.power_floor)
    was_1d = power.ndim == 1
    if was_1d:
        power = power[None, :]
    num_time, num_range = power.shape
    cuts = [int(value) for value in cut_indices]
    if not cuts or min(cuts) < 0 or max(cuts) >= num_range:
        raise ValueError(f"CUT indices are outside [0, {num_range - 1}]: {cuts}")
    scores = np.full((num_time, len(cuts)), np.nan, dtype=np.float64)
    guard = int(config.guard_cells)
    ref_each_side = int(config.reference_cells_each_side)
    for output_index, cut in enumerate(cuts):
        left_start = max(0, cut - guard - ref_each_side)
        left_end = max(0, cut - guard)
        right_start = min(num_range, cut + guard + 1)
        right_end = min(num_range, right_start + ref_each_side)
        reference_parts = []
        if left_end > left_start:
            reference_parts.append(power[:, left_start:left_end])
        if right_end > right_start:
            reference_parts.append(power[:, right_start:right_end])
        if not reference_parts:
            continue
        reference = np.concatenate(reference_parts, axis=1)
        order_index = min(
            reference.shape[1] - 1,
            max(0, int(np.ceil(config.order_quantile * reference.shape[1])) - 1),
        )
        noise = np.partition(reference, order_index, axis=1)[:, order_index]
        scores[:, output_index] = 10.0 * np.log10(power[:, cut] / np.maximum(noise, config.power_floor))
    return scores[0] if was_1d else scores


def os_cfar_log_scores(amplitude: np.ndarray, config: OSCFARConfig = OSCFARConfig()) -> np.ndarray:
    """Return OS-CFAR scores for every CUT in the supplied range profile."""

    values = np.asarray(amplitude)
    num_range = int(values.shape[-1])
    return os_cfar_log_scores_for_cuts(values, range(num_range), config)


def calibrate_thresholds(
    log_scores: np.ndarray,
    calibration_h0: np.ndarray,
    requested_pfa: Iterable[float],
) -> dict[float, float]:
    """Calibrate conservative dB thresholds from pure-clutter samples only."""

    scores = np.asarray(log_scores, dtype=np.float64)
    mask = np.asarray(calibration_h0, dtype=bool)
    if scores.shape != mask.shape:
        raise ValueError(f"score/mask shape mismatch: {scores.shape} vs {mask.shape}")
    values = scores[mask & np.isfinite(scores)]
    if values.size == 0:
        raise ValueError("No finite pure-clutter samples are available for OS-CFAR calibration")
    thresholds: dict[float, float] = {}
    for pfa in requested_pfa:
        alpha = float(pfa)
        if not 0.0 < alpha < 1.0:
            raise ValueError(f"Requested Pfa must be in (0, 1), got {alpha}")
        # Higher interpolation is conservative for the finite calibration set.
        thresholds[alpha] = float(np.quantile(values, 1.0 - alpha, method="higher"))
    return thresholds


def evaluate_os_cfar(
    log_scores: np.ndarray,
    evaluation_h0: np.ndarray,
    evaluation_h1: np.ndarray,
    thresholds: dict[float, float],
) -> list[dict[str, float | int]]:
    """Evaluate fixed thresholds on disjoint H0/H1 samples."""

    scores = np.asarray(log_scores, dtype=np.float64)
    h0 = np.asarray(evaluation_h0, dtype=bool)
    h1 = np.asarray(evaluation_h1, dtype=bool)
    if scores.shape != h0.shape or scores.shape != h1.shape:
        raise ValueError("OS-CFAR score and evaluation-mask shapes must match")
    h0_values = scores[h0 & np.isfinite(scores)]
    h1_values = scores[h1 & np.isfinite(scores)]
    if h0_values.size == 0 or h1_values.size == 0:
        raise ValueError("Both evaluation H0 and H1 must contain finite samples")
    labels = np.concatenate([np.zeros(h0_values.size, dtype=np.uint8), np.ones(h1_values.size, dtype=np.uint8)])
    all_scores = np.concatenate([h0_values, h1_values])
    auc = float(roc_auc_score(labels, all_scores))
    rows = []
    for requested_pfa, threshold in sorted(thresholds.items()):
        h0_detected = h0_values > threshold
        h1_detected = h1_values > threshold
        rows.append(
            {
                "requested_pfa": float(requested_pfa),
                "threshold_db": float(threshold),
                "h0_count": int(h0_values.size),
                "false_alarms": int(np.count_nonzero(h0_detected)),
                "empirical_pfa": float(np.mean(h0_detected)),
                "h1_count": int(h1_values.size),
                "detections": int(np.count_nonzero(h1_detected)),
                "pd": float(np.mean(h1_detected)),
                "roc_auc": auc,
            }
        )
    return rows

"""One-off audited estimated-output-SCR recomputation for existing results.

This utility deliberately does not change a training model, a task definition,
or a detector threshold.  It updates the already-existing
``detect/lstm_os_results`` task folders.
"""

from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import sys
from pathlib import Path

import numpy as np


DETECT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = DETECT_DIR.parent
SCRIPT_DIR = PROJECT_ROOT / "scripts"
for entry in (str(PROJECT_ROOT), str(SCRIPT_DIR), str(DETECT_DIR)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

from detection_protocol import sha256_file, write_csv, write_json  # noqa: E402
from radar_detection_runner import _load_model, _time_marks, load_source_task  # noqa: E402
from radar_journal_lstm_os_runner import _training_scaler, load_radar_cache  # noqa: E402
from traditional_os_cfar import OSCFARConfig  # noqa: E402
from utils.config_args import parse_main_args  # noqa: E402
from utils.tools import recursive_forecast  # noqa: E402

import scripts.radar_experiment_runner as source_runner  # noqa: E402


RESULT_ROOT = DETECT_DIR / "lstm_os_results"
CACHE_DIR = DETECT_DIR / "cache" / "radar_journal_target"
CACHE_MANIFEST_PATH = CACHE_DIR / "radar_journal_2022_20221112210100_HH_T1_seaclutter.meta_radar_target.json"
TASKS = (
    (
        "run_radar_journal_task1_cross_range_bin.py",
        "radar_journal_2022_cross_range_bin",
    ),
    (
        "run_radar_journal_task5_original_time_split.py",
        "radar_journal_task5_original_time_split",
    ),
)
METHODS = ("LSTM", "S2IPLLM")
CALIBRATION_FRACTION = 0.20
BOOTSTRAP_REPETITIONS = 1000
BOOTSTRAP_BLOCK_LENGTH = 256
OS_CONFIG = OSCFARConfig(
    guard_cells=14,
    reference_cells_each_side=24,
    order_quantile=0.625,
    power_floor=1e-12,
)


def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _fingerprint(payload: object) -> str:
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _selected_args(task_module, model_name: str):
    matches = [item for item in source_runner.all_runs() if str(item["model"]) == model_name]
    if len(matches) != 1:
        raise RuntimeError(f"Expected exactly one {model_name} source specification, found {len(matches)}")
    spec = matches[0]
    family_args = source_runner.DEEP_TRAIN_ARGS if str(spec["family"]) == "deep" else source_runner.LLM_TRAIN_ARGS
    args = parse_main_args(source_runner.run_cli_args(task_module.COMMON_ARGS, family_args, spec))
    checkpoint = source_runner.result_dir_for_run(args, 0) / "checkpoints" / "checkpoint"
    state_path = checkpoint.parent / "training_state.json"
    if not checkpoint.exists() or not state_path.exists():
        raise FileNotFoundError(f"Missing completed source checkpoint/state: {checkpoint}")
    state = _read_json(state_path)
    if int(state.get("completed_epochs", 0)) < int(args.train_epochs) or not state.get("final_evaluation_done", False):
        raise RuntimeError(f"Source run is not complete: {checkpoint.parent}")
    return spec, args, checkpoint, state


def _infer_first_step(
    model,
    args,
    arrays: dict[str, np.ndarray],
    data_min: float,
    data_range: float,
    device,
    batch_size: int = 128,
):
    """Reproduce the formal detector's first-horizon forecast and its score."""

    import torch

    clean = np.asarray(arrays["clean"], dtype=np.float32)
    raw = np.asarray(arrays["raw"], dtype=np.float32)
    num_pulse, num_bin = clean.shape
    seq_len, pred_len = int(args.seq_len), int(args.pred_len)
    starts = np.arange(0, num_pulse - seq_len - pred_len + 1, int(args.predict_stride), dtype=np.int64)
    if starts.size == 0:
        raise ValueError("No valid prediction windows are available")
    bin_ids = np.repeat(np.arange(num_bin, dtype=np.int16), starts.size)
    start_ids = np.tile(starts, num_bin)
    target_positions = start_ids + seq_len
    marks = _time_marks(np.arange(num_pulse, dtype=np.int64))
    normalized = (clean - data_min) / data_range
    predictions = np.empty(start_ids.size, dtype=np.float32)
    x_offsets = np.arange(seq_len, dtype=np.int64)
    y_offsets = np.arange(int(args.label_len) + pred_len, dtype=np.int64)
    epsilon = max(float(np.median(clean)) * 1e-6, 1e-12)

    with torch.inference_mode():
        for lower in range(0, start_ids.size, int(batch_size)):
            upper = min(lower + int(batch_size), start_ids.size)
            batch_starts = start_ids[lower:upper]
            batch_bins = bin_ids[lower:upper].astype(np.int64, copy=False)
            x_indices = batch_starts[:, None] + x_offsets[None, :]
            y_indices = batch_starts[:, None] + seq_len - int(args.label_len) + y_offsets[None, :]
            batch_x = torch.from_numpy(normalized[x_indices, batch_bins[:, None]][:, :, None]).to(
                device=device, dtype=torch.float32
            )
            batch_x_mark = torch.from_numpy(marks[x_indices]).to(device=device, dtype=torch.float32)
            batch_y_mark = torch.from_numpy(marks[y_indices]).to(device=device, dtype=torch.float32)
            outputs = recursive_forecast(args, model, batch_x, batch_x_mark, batch_y_mark, horizon=pred_len)
            first_prediction = outputs[:, 0, 0].detach().float().cpu().numpy()
            if not np.all(np.isfinite(first_prediction)):
                raise FloatingPointError(f"{args.model} produced non-finite first-step forecasts")
            predictions[lower:upper] = first_prediction * data_range + data_min

    observations = raw[target_positions, bin_ids.astype(np.int64)]
    scores = (
        np.log(np.maximum(observations, epsilon)) - np.log(np.maximum(predictions, epsilon))
    ).astype(np.float32)
    return predictions, observations, scores, bin_ids, target_positions, float(epsilon)


def _model_reproduction_check(
    result_rows: list[dict[str, object]],
    model_name: str,
    scores: np.ndarray,
    bin_ids: np.ndarray,
    target_positions: np.ndarray,
    h0_count: int,
    calibration_cut: int,
) -> list[dict[str, object]]:
    evaluation = target_positions >= calibration_cut
    h0 = evaluation & (bin_ids < h0_count)
    h1 = evaluation & (bin_ids >= h0_count)
    expected = [row for row in result_rows if str(row.get("forecast_model")) == model_name]
    if len(expected) != 3:
        raise RuntimeError(f"Expected three retained {model_name} rows, found {len(expected)}")
    checks = []
    tolerance = 1.5e-5  # One changed binary decision is 5.3e-6 (H0) or 6.8e-6 (H1).
    for row in expected:
        threshold = float(row["threshold"])
        actual_pfa = float(np.mean(scores[h0] > threshold))
        actual_pd = float(np.mean(scores[h1] > threshold))
        expected_pfa = float(row["empirical_pfa"])
        expected_pd = float(row["pd"])
        passed = abs(actual_pfa - expected_pfa) <= tolerance and abs(actual_pd - expected_pd) <= tolerance
        checks.append(
            {
                "requested_pfa": float(row["requested_pfa"]),
                "threshold": threshold,
                "expected_empirical_pfa": expected_pfa,
                "recomputed_empirical_pfa": actual_pfa,
                "expected_pd": expected_pd,
                "recomputed_pd": actual_pd,
                "passed": bool(passed),
            }
        )
    if not all(item["passed"] for item in checks):
        raise RuntimeError(f"{model_name} forecast-residual reproduction check failed: {checks}")
    return checks


def _os_reference_power(
    mat_path: Path,
    variable: str,
    target_bins: np.ndarray,
    target_positions: np.ndarray,
    config: OSCFARConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Return tuned OS-CFAR clutter powers at the held-out H1 coordinates."""

    import h5py

    unique_positions = np.unique(target_positions)
    if unique_positions.size == 0:
        raise ValueError("No H1 evaluation positions are available for OS-CFAR")
    reference_ranges: list[np.ndarray] = []
    for cut in target_bins.astype(np.int64):
        left = np.arange(cut - config.guard_cells - config.reference_cells_each_side, cut - config.guard_cells)
        right = np.arange(cut + config.guard_cells + 1, cut + config.guard_cells + 1 + config.reference_cells_each_side)
        reference_ranges.append(np.concatenate([left, right]))
    all_references = np.concatenate(reference_ranges)
    low, high = int(all_references.min()), int(all_references.max())

    with h5py.File(mat_path, "r") as handle:
        dataset = handle[variable]
        if low < 0 or high >= int(dataset.shape[0]):
            raise ValueError("Tuned OS-CFAR reference windows exceed raw range profile")
        structured = dataset[low : high + 1, :]
        if structured.dtype.fields is None or not {"real", "imag"}.issubset(structured.dtype.fields):
            raise TypeError(f"Unexpected complex MAT layout: {structured.dtype}")
        complex_rows = structured["real"].astype(np.float32) + 1j * structured["imag"].astype(np.float32)
        reference_power = np.square(np.abs(complex_rows).astype(np.float32, copy=False)).astype(np.float64)

    selected_power = reference_power[:, unique_positions]
    clutter_power = np.empty((unique_positions.size, target_bins.size), dtype=np.float64)
    for index, cut in enumerate(target_bins.astype(np.int64)):
        left = np.arange(cut - config.guard_cells - config.reference_cells_each_side, cut - config.guard_cells) - low
        right = np.arange(cut + config.guard_cells + 1, cut + config.guard_cells + 1 + config.reference_cells_each_side) - low
        reference = np.concatenate([selected_power[left], selected_power[right]], axis=0)
        order_index = int(math.ceil(config.order_quantile * reference.shape[0])) - 1
        clutter_power[:, index] = np.partition(reference, order_index, axis=0)[order_index]
    return unique_positions, np.maximum(clutter_power, float(config.power_floor))


def _bootstrap_scr_ci(signal_power: np.ndarray, clutter_power: np.ndarray, seed: int) -> tuple[float | None, float | None]:
    n = int(signal_power.size)
    if n == 0 or not np.any(signal_power > 0.0) or not np.any(clutter_power > 0.0):
        return None, None
    block = min(BOOTSTRAP_BLOCK_LENGTH, n)
    blocks_needed = int(math.ceil(n / block))
    offsets = np.arange(block, dtype=np.int64)
    rng = np.random.default_rng(seed)
    values = np.empty(BOOTSTRAP_REPETITIONS, dtype=np.float64)
    for index in range(BOOTSTRAP_REPETITIONS):
        starts = rng.integers(0, n, size=blocks_needed, endpoint=False)
        selected = ((starts[:, None] + offsets[None, :]) % n).reshape(-1)[:n]
        numerator = float(np.sum(signal_power[selected]))
        denominator = float(np.sum(clutter_power[selected]))
        values[index] = 10.0 * np.log10(numerator / denominator) if numerator > 0.0 and denominator > 0.0 else np.nan
    values = values[np.isfinite(values)]
    if values.size == 0:
        return None, None
    low, high = np.quantile(values, [0.025, 0.975])
    return float(low), float(high)


def _scr_metrics(
    cut_power: np.ndarray,
    clutter_power: np.ndarray,
    positions: np.ndarray,
    seed: int,
) -> dict[str, object]:
    """Summarize a method-dependent positive-excess-power SCR estimate."""

    cut = np.asarray(cut_power, dtype=np.float64)
    clutter = np.maximum(np.asarray(clutter_power, dtype=np.float64), 1e-12)
    if cut.shape != clutter.shape or cut.ndim != 1 or positions.shape != cut.shape:
        raise ValueError("SCR power and coordinate arrays must be aligned one-dimensional arrays")
    if not np.all(np.isfinite(cut)) or not np.all(np.isfinite(clutter)) or np.any(cut < 0.0):
        raise ValueError("SCR inputs contain invalid powers")

    excess = cut - clutter
    estimated_signal = np.maximum(excess, 0.0)
    order = np.argsort(positions, kind="mergesort")
    ordered_times = positions[order]
    _, first = np.unique(ordered_times, return_index=True)
    signal_per_time = np.add.reduceat(estimated_signal[order], first)
    clutter_per_time = np.add.reduceat(clutter[order], first)
    ci_low, ci_high = _bootstrap_scr_ci(signal_per_time, clutter_per_time, seed)
    signal_total = float(np.sum(estimated_signal))
    clutter_total = float(np.sum(clutter))
    cut_total = float(np.sum(cut))
    estimated_scr_db = float(10.0 * np.log10(signal_total / clutter_total)) if signal_total > 0.0 else None
    cut_clutter_db = float(10.0 * np.log10(cut_total / clutter_total)) if cut_total > 0.0 else None
    sample_ratio_db = 10.0 * np.log10(np.maximum(cut, 1e-12) / clutter)
    q25, median, q75 = np.quantile(sample_ratio_db, [0.25, 0.50, 0.75])
    return {
        "evaluation_h1_sample_count": int(cut.size),
        "evaluation_time_count": int(signal_per_time.size),
        "cut_power_sum": cut_total,
        "estimated_clutter_power_sum": clutter_total,
        "positive_excess_power_sum": signal_total,
        "estimated_output_scr_db": estimated_scr_db,
        "estimated_output_scr_ci_95_low_db": ci_low,
        "estimated_output_scr_ci_95_high_db": ci_high,
        "cut_to_estimated_clutter_power_ratio_db": cut_clutter_db,
        "cut_to_clutter_sample_ratio_q25_db": float(q25),
        "cut_to_clutter_sample_ratio_median_db": float(median),
        "cut_to_clutter_sample_ratio_q75_db": float(q75),
        "nonpositive_excess_fraction": float(np.mean(excess <= 0.0)),
        "positive_excess_fraction": float(np.mean(excess > 0.0)),
        "mean_cut_power": float(np.mean(cut)),
        "mean_estimated_clutter_power": float(np.mean(clutter)),
        "mean_positive_excess_power": float(np.mean(estimated_signal)),
    }


def _method_row(
    task_name: str,
    model_name: str,
    detector: str,
    checkpoint: Path | None,
    checkpoint_hash: str | None,
    arrays: dict[str, np.ndarray],
    positions: np.ndarray,
    cut_power: np.ndarray,
    clutter_power: np.ndarray,
    seed: int,
    extra: dict[str, object],
) -> dict[str, object]:
    metrics = _scr_metrics(cut_power, clutter_power, positions, seed)
    return {
        "task": task_name,
        "condition": "default",
        "forecast_model": model_name,
        "detector": detector,
        "checkpoint": None if checkpoint is None else str(checkpoint.resolve()),
        "checkpoint_sha256": checkpoint_hash,
        "source_mat_sha256": sha256_file(Path(str(CACHE_MANIFEST["mat_path"]))),
        "target_bins_0based": [int(value) for value in arrays["target_bins"].tolist()],
        "evaluation_time_start": int(np.min(positions)),
        "evaluation_time_end": int(np.max(positions)),
        "calibration_fraction_excluded": CALIBRATION_FRACTION,
        "clutter_estimator": extra.pop("clutter_estimator"),
        **metrics,
        **extra,
    }


def _write_task_results(task_dir: Path, rows: list[dict[str, object]], protocol: dict[str, object]) -> None:
    write_csv(task_dir / "estimated_output_scr_metrics.csv", rows)
    write_json(task_dir / "estimated_output_scr_metrics.json", {"protocol": protocol, "rows": rows})
    manifest_path = task_dir / "experiment_manifest.json"
    manifest = _read_json(manifest_path)
    manifest["estimated_output_scr"] = {
        "summary_csv": "estimated_output_scr_metrics.csv",
        "summary_json": "estimated_output_scr_metrics.json",
        "protocol_fingerprint": _fingerprint(protocol),
        "interpretation": protocol["interpretation"],
        "formula": protocol["formula"],
        "evaluation_scope": protocol["evaluation_scope"],
    }
    write_json(manifest_path, manifest)


def main() -> int:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for strict checkpoint reconstruction in this environment")
    device = torch.device("cuda:0")
    global CACHE_MANIFEST
    CACHE_MANIFEST = _read_json(CACHE_MANIFEST_PATH)
    arrays = load_radar_cache(CACHE_DIR, CACHE_MANIFEST)
    raw = np.asarray(arrays["raw"], dtype=np.float32)
    h0_count = int(np.asarray(arrays["h0_bins"]).size)
    target_bins = np.asarray(arrays["target_bins"], dtype=np.int16)
    calibration_cut = int(raw.shape[0] * CALIBRATION_FRACTION)
    metadata = _read_json(Path(str(CACHE_MANIFEST["metadata_path"])))
    mat_path = Path(str(CACHE_MANIFEST["mat_path"]))
    variable = str(metadata["variable"])

    for task_index, (source_script, task_name) in enumerate(TASKS):
        task_dir = RESULT_ROOT / task_name
        source_path, task_module = load_source_task(source_script)
        if str(task_module.GROUP_NAME) != task_name:
            raise RuntimeError(f"Task name mismatch: {task_module.GROUP_NAME} vs {task_name}")
        retained_manifest = _read_json(task_dir / "experiment_manifest.json")
        if str(retained_manifest.get("source_task_sha256")) != sha256_file(source_path):
            raise RuntimeError(f"Source task hash differs from retained detection result: {task_name}")
        retained_rows = _read_json(task_dir / "per_source_metrics.json")
        output_rows: list[dict[str, object]] = []
        protocol = {
            "schema_version": "estimated_output_scr_v1",
            "name": "method-dependent estimated output SCR",
            "interpretation": (
                "This is not a physical ground-truth input SCR. RadarJournal provides a target-range prior but no "
                "per-pulse target label or same-coordinate target-free clutter realization. It is a method-dependent "
                "post-estimation quantity and must not be used to claim an independently measured target power."
            ),
            "formula": (
                "P_CUT=|z_CUT|^2; P_C_hat is each method's clutter-power estimate; "
                "P_S_hat=max(P_CUT-P_C_hat,0); estimated_output_SCR_dB=10log10(sum(P_S_hat)/sum(P_C_hat))."
            ),
            "supplementary_ratio": "CUT-to-estimated-clutter power ratio is reported separately as 10log10(sum(P_CUT)/sum(P_C_hat)).",
            "evaluation_scope": (
                "Only the final 80% chronological prediction positions (target_position >= 26214) in the 14 metadata "
                "target range bins 442-455 are included. The first 20% calibration segment is excluded."
            ),
            "methods": {
                "LSTM": "P_C_hat=max(one-step forecast amplitude, score_epsilon)^2; forecast input is the retained cleaned/interpolated clutter history.",
                "S2IPLLM": "P_C_hat=max(one-step forecast amplitude, score_epsilon)^2; forecast input is the retained cleaned/interpolated clutter history.",
                "OS-CFAR": "P_C_hat=the 0.625 ordered reference-cell power from 24 cells on each side after 14 guard cells.",
            },
            "uncertainty": "95% moving-block bootstrap over evaluation times; 1000 repetitions, block length 256, seed fixed per task/method.",
            "research_basis": [
                "Rohling (1983), Radar CFAR Thresholding in Clutter and Multiple Target Situations, DOI:10.1109/TAES.1983.309350.",
                "Liu et al. (2014), Small target detection in sea clutter based on linear prediction, DOI:10.1109/ICITEC.2014.7105607.",
                "Luo et al. (2022), Low Observable Radar Target Detection Method within Sea Clutter Based on Correlation Estimation, DOI:10.3390/rs14092233.",
            ],
            "source_cache_sha256": sha256_file(CACHE_DIR / str(CACHE_MANIFEST["cache_file"])),
            "source_mat_sha256": sha256_file(mat_path),
            "os_cfar": {
                "guard_cells": OS_CONFIG.guard_cells,
                "reference_cells_each_side": OS_CONFIG.reference_cells_each_side,
                "order_quantile": OS_CONFIG.order_quantile,
                "power_floor": OS_CONFIG.power_floor,
            },
        }

        for method_index, model_name in enumerate(METHODS):
            _, args, checkpoint, state = _selected_args(task_module, model_name)
            expected_hash = None
            for item in retained_manifest.get("additional_runs", []):
                if str(item.get("model")) == model_name:
                    expected_hash = str(item.get("checkpoint_sha256"))
            if model_name == "LSTM":
                matching_lstm_rows = [row for row in retained_rows if str(row.get("forecast_model")) == "LSTM"]
                if not matching_lstm_rows:
                    raise RuntimeError("Retained LSTM detection rows are missing")
                expected_hash = str(matching_lstm_rows[0]["checkpoint_sha256"])
            actual_hash = sha256_file(checkpoint)
            if expected_hash != actual_hash:
                raise RuntimeError(f"Checkpoint hash mismatch for {task_name}/{model_name}")
            data_min, data_range = _training_scaler(args)
            model = _load_model(args, checkpoint, device)
            try:
                prediction, observation, scores, bin_ids, target_positions, epsilon = _infer_first_step(
                    model, args, arrays, data_min, data_range, device
                )
            finally:
                del model
                gc.collect()
                torch.cuda.empty_cache()
            checks = _model_reproduction_check(
                retained_rows, model_name, scores, bin_ids, target_positions, h0_count, calibration_cut
            )
            h1 = (target_positions >= calibration_cut) & (bin_ids >= h0_count)
            h1_positions = target_positions[h1]
            h1_offsets = bin_ids[h1].astype(np.int64) - h0_count
            h1_cut = np.square(np.maximum(observation[h1].astype(np.float64), epsilon))
            h1_clutter = np.square(np.maximum(prediction[h1].astype(np.float64), epsilon))
            output_rows.append(
                _method_row(
                    task_name,
                    model_name,
                    f"{model_name} forecast-residual",
                    checkpoint,
                    actual_hash,
                    arrays,
                    h1_positions,
                    h1_cut,
                    h1_clutter,
                    20_260_000 + task_index * 10_000 + method_index,
                    {
                        "clutter_estimator": "one-step forecast amplitude squared with detector score_epsilon floor",
                        "score_epsilon": epsilon,
                        "forecast_best_epoch": int(state.get("best_epoch")),
                        "forecast_prediction_floor_fraction": float(np.mean(prediction[h1] <= epsilon)),
                        "detector_metric_reproduction": checks,
                    },
                )
            )

        if not output_rows:
            raise RuntimeError("No forecast H1 coordinates were reconstructed")
        h1_positions_for_os = h1_positions
        h1_cut_power = h1_cut
        unique_positions, os_clutter_by_time_and_bin = _os_reference_power(
            mat_path, variable, target_bins, h1_positions_for_os, OS_CONFIG
        )
        time_indices = np.searchsorted(unique_positions, h1_positions_for_os)
        if not np.array_equal(unique_positions[time_indices], h1_positions_for_os):
            raise RuntimeError("OS-CFAR evaluation coordinates are not aligned")
        os_clutter = os_clutter_by_time_and_bin[time_indices, h1_offsets]
        os_scores = 10.0 * np.log10(h1_cut_power / os_clutter)
        os_expected = [row for row in retained_rows if str(row.get("forecast_model")) == "N/A"]
        if len(os_expected) != 3:
            raise RuntimeError(f"Expected three retained OS-CFAR rows, found {len(os_expected)}")
        os_checks = []
        tolerance = 1.5e-5
        for row in os_expected:
            recomputed_pd = float(np.mean(os_scores > float(row["threshold"])))
            expected_pd = float(row["pd"])
            passed = abs(recomputed_pd - expected_pd) <= tolerance
            os_checks.append(
                {
                    "requested_pfa": float(row["requested_pfa"]),
                    "threshold_db": float(row["threshold"]),
                    "expected_pd": expected_pd,
                    "recomputed_pd": recomputed_pd,
                    "passed": passed,
                }
            )
        if not all(item["passed"] for item in os_checks):
            raise RuntimeError(f"Tuned OS-CFAR H1 reproduction check failed: {os_checks}")
        output_rows.append(
            _method_row(
                task_name,
                "N/A",
                "OS-CFAR",
                None,
                None,
                arrays,
                h1_positions_for_os,
                h1_cut_power,
                os_clutter,
                20_260_000 + task_index * 10_000 + 2,
                {
                    "clutter_estimator": "tuned two-sided OS-CFAR ordered reference-cell power",
                    "os_guard_cells": OS_CONFIG.guard_cells,
                    "os_reference_cells_each_side": OS_CONFIG.reference_cells_each_side,
                    "os_order_quantile": OS_CONFIG.order_quantile,
                    "detector_metric_reproduction": os_checks,
                },
            )
        )
        _write_task_results(task_dir, output_rows, protocol)
        print(f"[done] {task_name} -> {task_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

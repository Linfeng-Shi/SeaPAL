"""Strict LSTM residual and pure OS-CFAR detection experiments for Tasks 1-5."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import re
import sys
from pathlib import Path

import numpy as np


DETECT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = DETECT_DIR.parent
SOURCE_SCRIPT_DIR = PROJECT_ROOT / "scripts"
for path in (str(PROJECT_ROOT), str(SOURCE_SCRIPT_DIR), str(DETECT_DIR)):
    if path not in sys.path:
        sys.path.insert(0, path)

from detection_protocol import (  # noqa: E402
    add_identity,
    aggregate_file_metrics,
    evaluate_file_scores,
    jsonable_args,
    sha256_file,
    write_csv,
    write_json,
)
from radar_detection_runner import (  # noqa: E402
    _load_model,
    _time_marks,
    experiment_condition,
    load_source_task,
    source_runs,
)
from traditional_os_cfar import OSCFARConfig, os_cfar_log_scores_for_cuts  # noqa: E402
from utils.config_args import parse_main_args  # noqa: E402


PROTOCOL_VERSION = "radarjournal_lstm_residual_vs_os_cfar_v1"


def _read_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _resolve_mat_path(metadata_path: Path, metadata: dict[str, object]) -> Path:
    raw = str(metadata.get("mat_path", "") or "").replace("\\", "/")
    candidate = Path(raw)
    if candidate.is_absolute() and candidate.exists():
        return candidate
    candidates = [
        PROJECT_ROOT / raw,
        metadata_path.parent / Path(raw).name,
    ]
    for item in candidates:
        if item.exists():
            return item.resolve()
    raise FileNotFoundError(
        f"RadarJournal raw MAT required for target detection is unavailable. "
        f"metadata={metadata_path}; declared_mat={raw}"
    )


def _meta_for_sea_state(sea_state: int) -> Path:
    root = PROJECT_ROOT / "dataset" / "sea_clutter" / "radar_journal_all_sea_states" / f"sea_state{int(sea_state)}"
    matches = sorted(root.rglob("*.meta.json"))
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected one RadarJournal metadata file for sea state {sea_state}, found {matches}")
    return matches[0]


def _range_values(ranges: list[object]) -> np.ndarray:
    values: list[int] = []
    for item in ranges:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError(f"Invalid target range: {item}")
        start, end = int(item[0]), int(item[1])
        if end < start:
            raise ValueError(f"Invalid target range: {item}")
        values.extend(range(start, end + 1))
    return np.asarray(sorted(set(values)), dtype=np.int16)


def _cache_path(cache_dir: Path, metadata_path: Path) -> Path:
    return cache_dir / f"{metadata_path.stem}_radar_target.npz"


def _load_hdf5_complex_rows(dataset, start: int, end: int) -> np.ndarray:
    values = dataset[:, start:end]
    if values.dtype.fields is None or not {"real", "imag"}.issubset(values.dtype.fields):
        raise TypeError(f"Unexpected HDF5 complex layout: {values.dtype}")
    return values["real"].astype(np.float32) + 1j * values["imag"].astype(np.float32)


def _validate_csv_alignment(metadata: dict[str, object], raw_amplitude: np.ndarray, h0_bins: np.ndarray) -> float:
    import pandas as pd

    csv_path = Path(str(metadata["output_csv"]).replace("\\", "/"))
    if not csv_path.is_absolute():
        csv_path = PROJECT_ROOT / csv_path
    if not csv_path.exists():
        raise FileNotFoundError(f"RadarJournal clutter CSV is unavailable for raw-MAT audit: {csv_path}")
    first_bin = int(h0_bins[0])
    values = np.empty(0, dtype=np.float32)
    for frame in pd.read_csv(csv_path, usecols=["range_bin", "amplitude"], chunksize=65536):
        selected = frame.loc[frame["range_bin"] == first_bin, "amplitude"].to_numpy(dtype=np.float32)
        if selected.size:
            values = np.concatenate((values, selected))[:16]
        if values.size == 16:
            break
    if values.size != 16:
        raise ValueError(f"Cannot read 16 CSV audit points for range_bin={first_bin} from {csv_path}")
    row = int(np.where(h0_bins == first_bin)[0][0])
    difference = float(np.max(np.abs(values - raw_amplitude[:16, row])))
    if difference > 0.02:
        raise ValueError(f"Raw MAT/CSV amplitude alignment failed: max_abs_diff={difference}")
    return difference


def prepare_radar_journal_target_cache(
    metadata_path: Path,
    cache_dir: Path,
    cfar_config: OSCFARConfig,
    chunk_size: int,
    rebuild: bool = False,
) -> dict[str, object]:
    metadata = _read_json(metadata_path)
    mat_path = _resolve_mat_path(metadata_path, metadata)
    target_ranges = list(metadata.get("target_bin_ranges", []))
    target_bins = _range_values(target_ranges)
    h0_source = metadata.get("task2_task4_range_bins", metadata.get("selected_range_bins", []))
    h0_bins = np.asarray([int(value) for value in h0_source], dtype=np.int16)
    if target_bins.size == 0 or h0_bins.size == 0 or np.intersect1d(target_bins, h0_bins).size:
        raise ValueError(f"Invalid target/H0 bin definition in {metadata_path}")
    guard = int(cfar_config.guard_cells)
    interpolation_ranges: list[tuple[np.ndarray, int, int]] = []
    for item in target_ranges:
        start, end = int(item[0]), int(item[1])
        interpolation_ranges.append(
            (
                np.arange(start, end + 1, dtype=np.int16),
                start - guard - 1,
                end + guard + 1,
            )
        )
    cache_path = _cache_path(cache_dir, metadata_path)
    manifest_path = cache_path.with_suffix(".json")
    source_signature = {
        "metadata_sha256": sha256_file(metadata_path),
        "mat_sha256": sha256_file(mat_path),
        "cfar": {
            "guard_cells": cfar_config.guard_cells,
            "reference_cells_each_side": cfar_config.reference_cells_each_side,
            "order_quantile": cfar_config.order_quantile,
        },
    }
    if not rebuild and cache_path.exists() and manifest_path.exists():
        cached_manifest = _read_json(manifest_path)
        if cached_manifest.get("source_signature") == source_signature and sha256_file(cache_path) == cached_manifest.get("cache_sha256"):
            return cached_manifest

    if mat_path.suffix.lower() != ".mat":
        raise ValueError(f"Unsupported RadarJournal raw source: {mat_path}")
    try:
        import h5py
    except ImportError as exc:
        raise RuntimeError("h5py is required to read the RadarJournal v7.3 MAT file") from exc

    cache_dir.mkdir(parents=True, exist_ok=True)
    with h5py.File(mat_path, "r") as handle:
        variable = str(metadata.get("variable", "amplitude_complex_T1"))
        if variable not in handle:
            raise KeyError(f"MAT variable {variable!r} is absent from {mat_path}")
        dataset = handle[variable]
        if dataset.ndim != 2 or dataset.shape[0] <= int(target_bins.max()):
            raise ValueError(f"Unexpected raw T1 shape {dataset.shape} in {mat_path}")
        num_range, num_pulse = map(int, dataset.shape)
        if any(left < 0 or right >= num_range for _, left, right in interpolation_ranges):
            raise ValueError("OS-CFAR guard/reference geometry exceeds the raw range profile")
        eval_bins = np.concatenate([h0_bins, target_bins])
        raw = np.empty((num_pulse, eval_bins.size), dtype=np.float32)
        clean = np.empty_like(raw)
        clean_real = np.empty_like(raw)
        clean_imag = np.empty_like(raw)
        os_scores = np.empty_like(raw)
        for start in range(0, num_pulse, int(chunk_size)):
            end = min(start + int(chunk_size), num_pulse)
            complex_profile = _load_hdf5_complex_rows(dataset, start, end)
            amplitude_profile = np.abs(complex_profile).T.astype(np.float32, copy=False)
            raw[start:end] = amplitude_profile[:, eval_bins]
            clean[start:end, : h0_bins.size] = raw[start:end, : h0_bins.size]
            clean_real[start:end, : h0_bins.size] = complex_profile[h0_bins].real.T
            clean_imag[start:end, : h0_bins.size] = complex_profile[h0_bins].imag.T
            target_column = h0_bins.size
            for group_bins, left_boundary, right_boundary in interpolation_ranges:
                left = complex_profile[left_boundary]
                right = complex_profile[right_boundary]
                for target_bin in group_bins:
                    ratio = (int(target_bin) - left_boundary) / float(right_boundary - left_boundary)
                    clutter_complex = (1.0 - ratio) * left + ratio * right
                    clean[start:end, target_column] = np.abs(clutter_complex).astype(np.float32)
                    clean_real[start:end, target_column] = clutter_complex.real.astype(np.float32)
                    clean_imag[start:end, target_column] = clutter_complex.imag.astype(np.float32)
                    target_column += 1
            os_scores[start:end] = os_cfar_log_scores_for_cuts(amplitude_profile, eval_bins, cfar_config).astype(np.float32)
            print(f"[radar_cache] {metadata_path.parent.name} pulses={start}:{end}/{num_pulse}", flush=True)

    csv_alignment_max_abs_diff = _validate_csv_alignment(metadata, raw, h0_bins)
    temporary = cache_path.with_suffix(cache_path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(
            handle,
            raw=raw,
            clean=clean,
            clean_real=clean_real,
            clean_imag=clean_imag,
            os_scores=os_scores,
            bins=eval_bins,
            h0_bins=h0_bins,
            target_bins=target_bins,
            pulses=np.arange(raw.shape[0], dtype=np.int64),
        )
    os.replace(temporary, cache_path)
    manifest = {
        "dataset": "SDRDSP",
        "target_source": "official target_bin_ranges",
        "metadata_path": str(metadata_path.resolve()),
        "mat_path": str(mat_path),
        "source_signature": source_signature,
        "cache_file": cache_path.name,
        "cache_sha256": sha256_file(cache_path),
        "sea_state": metadata.get("sea_state"),
        "h0_bins": h0_bins.tolist(),
        "target_bins": target_bins.tolist(),
        "guard_reference_bins": [
            [int(left), int(right)] for _, left, right in interpolation_ranges
        ],
        "num_pulses": int(raw.shape[0]),
        "csv_alignment_max_abs_diff": csv_alignment_max_abs_diff,
        "target_cleaning": "groupwise complex linear interpolation between guard-exterior range bins",
    }
    write_json(manifest_path, manifest)
    return manifest


def load_radar_cache(cache_dir: Path, manifest: dict[str, object]) -> dict[str, np.ndarray]:
    with np.load(cache_dir / str(manifest["cache_file"]), allow_pickle=False) as archive:
        return {name: archive[name] for name in archive.files}


def _set_dataset_dimensions(args, train_data) -> None:
    args.enc_in = int(train_data.enc_in)
    args.dec_in = int(getattr(train_data, "output_dim", train_data.enc_in))
    args.c_out = int(getattr(train_data, "output_dim", train_data.enc_in))
    args.target_idx = int(getattr(train_data, "target_idx", args.target_idx))
    args.output_indices = list(getattr(train_data, "output_indices", [args.target_idx]))
    args.output_cols = list(getattr(train_data, "output_cols", [args.target]))


def _training_scaler(args) -> tuple[float, float]:
    from data_provider.data_factory import data_provider

    train_data, _ = data_provider(args, "train")
    _set_dataset_dimensions(args, train_data)
    if not bool(getattr(args, "scale", 1)) or getattr(train_data, "scaler_type", "") != "minmax":
        raise ValueError("The LSTM target detector requires the source task's min-max scaler")
    index = int(train_data.target_idx)
    data_min = float(train_data.scaler.data_min_[index])
    data_range = float(train_data.scaler.data_range_[index])
    if not np.isfinite(data_min) or not np.isfinite(data_range) or data_range <= 0:
        raise ValueError("Invalid source-task min-max scaler")
    return data_min, data_range


def _lstm_log_residual_scores(model, args, arrays: dict[str, np.ndarray], data_min: float, data_range: float, batch_size: int, device):
    import torch
    from utils.tools import recursive_forecast

    clean = np.asarray(arrays["clean"], dtype=np.float32)
    raw = np.asarray(arrays["raw"], dtype=np.float32)
    num_pulse, num_bin = clean.shape
    seq_len, pred_len = int(args.seq_len), int(args.pred_len)
    starts = np.arange(0, num_pulse - seq_len - pred_len + 1, int(args.predict_stride), dtype=np.int64)
    if starts.size == 0:
        raise ValueError("Not enough RadarJournal pulses for the configured forecasting horizon")
    bin_ids = np.repeat(np.arange(num_bin, dtype=np.int16), starts.size)
    start_ids = np.tile(starts, num_bin)
    target_positions = start_ids + seq_len
    marks = _time_marks(np.arange(num_pulse, dtype=np.int64))
    normalized = (clean - data_min) / data_range
    scores = np.empty(start_ids.size, dtype=np.float32)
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
            batch_x = torch.from_numpy(normalized[x_indices, batch_bins[:, None]][:, :, None]).to(device=device, dtype=torch.float32)
            batch_x_mark = torch.from_numpy(marks[x_indices]).to(device=device, dtype=torch.float32)
            batch_y_mark = torch.from_numpy(marks[y_indices]).to(device=device, dtype=torch.float32)
            outputs = recursive_forecast(args, model, batch_x, batch_x_mark, batch_y_mark, horizon=pred_len)
            first_prediction = outputs[:, 0, 0].detach().float().cpu().numpy()
            if not np.all(np.isfinite(first_prediction)):
                raise FloatingPointError("LSTM produced non-finite one-step forecasts")
            prediction = first_prediction * data_range + data_min
            observation = raw[target_positions[lower:upper], batch_bins]
            scores[lower:upper] = np.log(np.maximum(observation, epsilon)) - np.log(np.maximum(prediction, epsilon))
    return scores, bin_ids, target_positions, epsilon


def _cache_os_scores(arrays: dict[str, np.ndarray], seq_len: int, pred_len: int, stride: int):
    values = np.asarray(arrays["os_scores"], dtype=np.float32)
    num_pulse, num_bin = values.shape
    starts = np.arange(0, num_pulse - seq_len - pred_len + 1, int(stride), dtype=np.int64)
    bin_ids = np.repeat(np.arange(num_bin, dtype=np.int16), starts.size)
    start_ids = np.tile(starts, num_bin)
    target_positions = start_ids + int(seq_len)
    return values[target_positions, bin_ids.astype(np.int64)], bin_ids, target_positions


def _target_states(task_name: str, spec: dict[str, object], args) -> list[int]:
    if "task2" in task_name:
        return [int(value) for value in spec.get("test_sea_states", [])]
    if "task4" in task_name:
        return [int(value) for value in str(args.radar_journal_sea_states).split(",") if value.strip()]
    if "task3" in task_name:
        raise RuntimeError("Task 3 requires the IPIX adapter; it is intentionally not substituted with RadarJournal data.")
    match = re.search(r"sea_state(\d+)", str(args.data_path))
    if not match:
        raise ValueError(f"Cannot infer RadarJournal target sea state from {args.data_path}")
    return [int(match.group(1))]


def _checkpoint_complete(result_dir: Path, args) -> tuple[Path, dict[str, object]]:
    checkpoint = result_dir / "checkpoints" / "checkpoint"
    state_path = result_dir / "checkpoints" / "training_state.json"
    if not checkpoint.exists() or not state_path.exists():
        raise FileNotFoundError(f"Missing LSTM checkpoint or state metadata: {result_dir}")
    state = _read_json(state_path)
    if int(state.get("completed_epochs", 0)) < int(args.train_epochs) or not bool(state.get("final_evaluation_done", False)):
        raise RuntimeError(f"LSTM source run is incomplete and cannot be used: {result_dir}; state={state}")
    return checkpoint, state


def _identity(task_module, spec, args, method: str) -> dict[str, object]:
    return {
        "task": str(task_module.GROUP_NAME),
        "condition": experiment_condition(spec),
        "forecast_model": "LSTM",
        "detector": method,
    }


def _evaluate_scores(scores, bin_ids, target_positions, arrays, calibration_fraction, seed):
    pulse_count = int(arrays["raw"].shape[0])
    calibration_flags = (target_positions < int(pulse_count * calibration_fraction))[None, :]
    return evaluate_file_scores(
        scores=np.asarray(scores, dtype=np.float32)[None, :],
        horizons=(0,),
        bin_ids=bin_ids,
        target_times=target_positions[None, :],
        bins=arrays["bins"],
        primary_bins=arrays["target_bins"],
        affected_bins=arrays["target_bins"],
        calibration_cut=0,
        pfa_values=(0.01, 0.001, 0.0001),
        bootstrap_repetitions=1000,
        block_length=256,
        seed=seed,
        calibration_flags=calibration_flags,
    )


def _write_result(output_dir: Path, rows: list[dict[str, object]], manifest: dict[str, object]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "experiment_manifest.json", manifest)
    write_csv(output_dir / "per_source_metrics.csv", rows)
    write_json(output_dir / "per_source_metrics.json", rows)
    aggregate: list[dict[str, object]] = []
    groups: dict[tuple[str, str, str], list[dict[str, object]]] = {}
    for row in rows:
        key = (str(row["condition"]), str(row["forecast_model"]), str(row["detector"]))
        groups.setdefault(key, []).append(row)
    for group_index, ((condition, forecast_model, detector), group_rows) in enumerate(sorted(groups.items())):
        aggregate.extend(
            add_identity(
                aggregate_file_metrics(group_rows, 1000, 2026 + group_index),
                {
                    "condition": condition,
                    "forecast_model": forecast_model,
                    "detector": detector,
                },
            )
        )
    write_csv(output_dir / "aggregate_metrics.csv", aggregate)
    write_json(output_dir / "aggregate_metrics.json", aggregate)


def build_cli(source_script_name: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run LSTM residual and pure OS-CFAR RadarJournal target detection.")
    parser.set_defaults(source_script=source_script_name)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output-root", type=Path, default=DETECT_DIR / "lstm_os_results")
    parser.add_argument("--cache-dir", type=Path, default=DETECT_DIR / "cache" / "radar_journal_target")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--raw-chunk-size", type=int, default=4096)
    parser.add_argument("--calibration-fraction", type=float, default=0.20)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--rebuild-cache", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def run_task(source_script_name: str, argv: list[str] | None = None) -> int:
    import radar_experiment_runner as source_runner

    cli = build_cli(source_script_name).parse_args(argv)
    if not 0.0 < cli.calibration_fraction < 1.0 or cli.batch_size < 1 or cli.raw_chunk_size < 1:
        raise ValueError("Invalid calibration fraction, batch size, or raw MAT chunk size")
    source_path, task_module = load_source_task(source_script_name)
    task_name = source_path.stem
    selected = [spec for spec in source_runs(task_module) if str(spec.get("model")) == "LSTM"]
    if len(selected) != 1 and "task2" not in task_name and "task4" not in task_name:
        raise RuntimeError(f"Expected one LSTM run for {task_name}, found {len(selected)}")
    cfar_config = OSCFARConfig()
    planned = []
    for spec in selected:
        args = parse_main_args(source_runner.run_cli_args(task_module.COMMON_ARGS, source_runner.DEEP_TRAIN_ARGS, spec))
        result_dir = source_runner.result_dir_for_run(args, 0)
        try:
            checkpoint, state = _checkpoint_complete(result_dir, args)
            states = _target_states(task_name, spec, args)
            metadata = [_meta_for_sea_state(state_id) for state_id in states]
            # Resolve early so dry runs reveal every unavailable source MAT.
            raw_paths = [_resolve_mat_path(path, _read_json(path)) for path in metadata]
            planned.append((spec, args, result_dir, checkpoint, state, metadata, raw_paths))
            status = "ready"
        except Exception as exc:
            planned.append((spec, args, result_dir, None, {"error": str(exc)}, [], []))
            status = f"blocked: {exc}"
        print(f"[plan] task={task_module.GROUP_NAME} condition={experiment_condition(spec)} {status}", flush=True)
    blocked = [item for item in planned if item[3] is None]
    if cli.dry_run:
        return 0 if not blocked else 2
    if blocked:
        details = "\n".join(f"- {experiment_condition(item[0])}: {item[4]['error']}" for item in blocked)
        raise RuntimeError("Strict LSTM/OS-CFAR experiment cannot substitute unavailable source data:\n" + details)
    import torch

    device = torch.device(cli.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA device requested but unavailable: {device}")

    all_rows: list[dict[str, object]] = []
    for spec, args, result_dir, checkpoint, state, metadata_paths, _ in planned:
        data_min, data_range = _training_scaler(args)
        model = _load_model(args, checkpoint, device)
        try:
            for index, metadata_path in enumerate(metadata_paths):
                cache_manifest = prepare_radar_journal_target_cache(
                    metadata_path, cli.cache_dir, cfar_config, cli.raw_chunk_size, rebuild=cli.rebuild_cache
                )
                arrays = load_radar_cache(cli.cache_dir, cache_manifest)
                lstm_scores, bin_ids, target_positions, epsilon = _lstm_log_residual_scores(
                    model, args, arrays, data_min, data_range, cli.batch_size, device
                )
                os_scores, os_bin_ids, os_positions = _cache_os_scores(
                    arrays, args.seq_len, args.pred_len, args.predict_stride
                )
                if not np.array_equal(bin_ids, os_bin_ids) or not np.array_equal(target_positions, os_positions):
                    raise RuntimeError("LSTM and OS-CFAR score coordinates differ")
                source_label = Path(str(cache_manifest["mat_path"])).name
                common = {
                    "dataset": "SDRDSP",
                    "target_source": "official target_bin_ranges",
                    "source_mat": source_label,
                    "sea_state": cache_manifest.get("sea_state"),
                    "source_mat_sha256": cache_manifest["source_signature"]["mat_sha256"],
                    "checkpoint": str(checkpoint),
                    "checkpoint_sha256": sha256_file(checkpoint),
                    "best_epoch": state.get("best_epoch"),
                    "source_scaler_min": data_min,
                    "source_scaler_range": data_range,
                    "calibration_fraction": cli.calibration_fraction,
                }
                lstm_rows = _evaluate_scores(lstm_scores, bin_ids, target_positions, arrays, cli.calibration_fraction, 2026 + index)
                os_rows = _evaluate_scores(os_scores, bin_ids, target_positions, arrays, cli.calibration_fraction, 3026 + index)
                for row in add_identity(lstm_rows, _identity(task_module, spec, args, "LSTM forecast-residual")):
                    row.update(common)
                    row["score_epsilon"] = epsilon
                    all_rows.append(row)
                for row in add_identity(os_rows, _identity(task_module, spec, args, "OS-CFAR")):
                    row.update(common)
                    row["os_guard_cells"] = cfar_config.guard_cells
                    row["os_reference_cells_each_side"] = cfar_config.reference_cells_each_side
                    row["os_order_quantile"] = cfar_config.order_quantile
                    all_rows.append(row)
        finally:
            del model
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
    output_dir = cli.output_root / str(task_module.GROUP_NAME)
    manifest = {
        "protocol_version": PROTOCOL_VERSION,
        "source_task": str(source_path),
        "source_task_sha256": sha256_file(source_path),
        "methods": ["LSTM forecast-residual", "OS-CFAR"],
        "lstm_horizon": 0,
        "pfa_values": [0.01, 0.001, 0.0001],
        "calibration": "first 20 percent chronological pure-clutter samples in each raw target file",
        "h1": "RadarJournal metadata target_bin_ranges",
        "h0": "RadarJournal selected non-target range bins",
        "target_clean_input": "complex linear interpolation between guard-exterior bins",
        "os_cfar": cfar_config.__dict__,
        "runs": [jsonable_args(item[1]) for item in planned],
    }
    _write_result(output_dir, all_rows, manifest)
    print(f"[done] {output_dir}", flush=True)
    return 0

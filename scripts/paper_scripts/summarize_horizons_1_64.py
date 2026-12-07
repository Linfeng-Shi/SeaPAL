import argparse
import copy
import csv
import json
import math
import os
import re
import sys
from datetime import date
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_provider.data_factory import data_provider
from run_main import build_model, build_test_loader
from scripts.radar_experiment_runner import (
    DEEP_TRAIN_ARGS,
    LLM_TRAIN_ARGS,
    result_dir_for_run,
    run_cli_args,
)
from utils.config_args import parse_main_args, set_seed
from utils.tools import load_content, recursive_forecast, select_future_target


OUTPUT_DIR = PROJECT_ROOT / "outputs" / "H1_64"
CONFIG_GLOB = "*/experiment_config.json"
EXCLUDED_OUTPUT_DIRS = {"H1_64"}
HORIZON_LIMIT = 64
RANGE_ENDS = (16, 32, 64)
METRIC_COLUMNS = ("mse", "mae", "rmse", "spectral_mae_db", "pearson")
SPECTRAL_DYNAMIC_RANGE_DB = 40.0
SPECTRAL_MIN_SEGMENT = 16
SPECTRAL_MAX_SEGMENT = 256
LOWER_IS_BETTER = {"mse", "mae", "rmse", "spectral_mae_db"}
MODEL_ORDER = {
    name: index
    for index, name in enumerate(
        ("AR", "DLinear", "LSTM", "Autoformer", "iTransformer", "TimeMixer", "TimeXer", "S2IPLLM")
    )
}
GROUP_METADATA = {
    "radar_journal_2022_cross_range_bin_t64_p512": (
        1,
        "任务 1：跨距离单元泛化",
        "默认",
    ),
    "radar_journal_cross_sea_state_ss45_t64_p512": (
        2,
        "任务 2：跨海况泛化",
        None,
    ),
    "radar_journal_few_shot_ss45_3settings_t64_p512_train20_val20_test60": (
        4,
        "任务 4：少样本海况预测",
        None,
    ),
    "radar_journal_task5_original_time_split_t64_p512": (
        5,
        "任务 5：原始时间切分基线",
        "默认",
    ),
}
CONDITION_ORDER = {
    "默认": 0,
    "训练 SS4，测试 SS5": 0,
    "训练 SS5，测试 SS4": 1,
    "SS4": 0,
    "SS5": 1,
    "SS4 + SS5": 2,
}
SUMMARY_RE = re.compile(r"epoch_(\d+)_test_horizon_full_curve_summary\.json$")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Recompute per-horizon H1-H64 metrics and H1-16/H1-32/H1-64 summaries."
    )
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--limit", type=int, default=0, help="Process at most N incomplete runs (0 means all).")
    parser.add_argument("--models", default="", help="Optional comma-separated model allow-list.")
    parser.add_argument(
        "--run-id-contains",
        default="",
        help="Optional case-insensitive substring filter applied to resolved run IDs.",
    )
    parser.add_argument("--force", action="store_true", help="Recompute runs already present in output JSON.")
    parser.add_argument(
        "--verify-tolerance",
        type=float,
        default=1e-3,
        help="Absolute tolerance for non-spectral GPU recomputation checks.",
    )
    parser.add_argument(
        "--verify-spectral-tolerance",
        type=float,
        default=0.1,
        help="Absolute dB tolerance for spectral_mae_db recomputation checks.",
    )
    return parser.parse_args()


def json_safe(value):
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def read_json(path, default):
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, rows):
    path.write_text(json.dumps(json_safe(rows), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_csv(path, rows):
    if not rows:
        path.write_text("", encoding="utf-8-sig")
        return
    fieldnames = []
    for row in rows:
        for name in row.keys():
            if name not in fieldnames:
                fieldnames.append(name)
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(json_safe(rows))


def condition_for(group_name, spec):
    if group_name == "radar_journal_cross_sea_state_ss45_t64_p512":
        train_state = int(spec["train_sea_state"])
        test_states = spec.get("test_sea_states", [])
        test_state = int(test_states[0]) if test_states else (5 if train_state == 4 else 4)
        return f"训练 SS{train_state}，测试 SS{test_state}"
    if group_name == "radar_journal_few_shot_ss45_3settings_t64_p512_train20_val20_test60":
        name = str(spec.get("name", "")).lower()
        if name.startswith("ss4_5_"):
            return "SS4 + SS5"
        if name.startswith("ss4_"):
            return "SS4"
        if name.startswith("ss5_"):
            return "SS5"
        raise ValueError(f"Cannot infer few-shot condition from run name: {name}")
    return GROUP_METADATA[group_name][2]


def load_run_specs(model_allowlist):
    specs = []
    for config_path in sorted((PROJECT_ROOT / "outputs").glob(CONFIG_GLOB)):
        group_name = config_path.parent.name
        if group_name in EXCLUDED_OUTPUT_DIRS or group_name not in GROUP_METADATA:
            continue
        payload = read_json(config_path, {})
        for run_spec in payload.get("runs", []):
            model = str(run_spec["model"])
            if model_allowlist and model.lower() not in model_allowlist:
                continue
            family_args = LLM_TRAIN_ARGS if run_spec.get("family") == "llm" else DEEP_TRAIN_ARGS
            cli_args = run_cli_args(payload["common_args"], family_args, run_spec)
            args = parse_main_args(cli_args)
            run_dir = result_dir_for_run(args, 0).resolve()
            if not run_dir.is_dir():
                raise FileNotFoundError(f"Expected run directory does not exist: {run_dir}")
            summary_paths = sorted(run_dir.glob("epoch_*_test_horizon_full_curve_summary.json"))
            if len(summary_paths) != 1:
                raise RuntimeError(f"Expected exactly one test summary in {run_dir}, found {len(summary_paths)}")
            match = SUMMARY_RE.search(summary_paths[0].name)
            best_epoch = int(match.group(1)) if match else None
            checkpoint = run_dir / "checkpoints" / "checkpoint"
            if not checkpoint.exists():
                raise FileNotFoundError(checkpoint)
            task_number, task_name, _ = GROUP_METADATA[group_name]
            reference_rows = read_json(summary_paths[0], [])
            reference_h1 = next((row for row in reference_rows if int(row["horizon_step"]) == 1), None)
            if reference_h1 is None:
                raise RuntimeError(f"Reference summary lacks H1: {summary_paths[0]}")
            reference_curve = run_dir / reference_h1["curve_csv_relative"]
            if not reference_curve.exists():
                raise FileNotFoundError(reference_curve)
            specs.append(
                {
                    "group": group_name,
                    "task_number": task_number,
                    "task": task_name,
                    "condition": condition_for(group_name, run_spec),
                    "model": model,
                    "args": args,
                    "run_dir": run_dir,
                    "run_id": f"{group_name}/{run_dir.name}",
                    "best_epoch": best_epoch,
                    "checkpoint": checkpoint,
                    "reference_summary": summary_paths[0],
                    "reference_h1_curve": reference_curve,
                }
            )
    return sorted(specs, key=run_sort_key)


def run_sort_key(spec):
    return (
        int(spec["task_number"]),
        CONDITION_ORDER.get(spec["condition"], 99),
        MODEL_ORDER.get(spec["model"], 99),
        spec["model"],
    )


def prepare_args_and_data(args):
    if not Path(args.root_path).is_absolute():
        args.root_path = str((PROJECT_ROOT / args.root_path).resolve())
    if getattr(args, "llm_model_path", "") and not Path(args.llm_model_path).is_absolute():
        args.llm_model_path = str((PROJECT_ROOT / args.llm_model_path).resolve())
    args.num_workers = 0
    args.save_full_curve_fig = 0
    set_seed(args.seed)
    train_data, _ = data_provider(args, "train")
    test_data, _, external_test_args = build_test_loader(args, train_data)
    if hasattr(train_data, "enc_in"):
        args.enc_in = train_data.enc_in
        args.c_out = getattr(train_data, "output_dim", train_data.enc_in)
        args.dec_in = args.c_out
        args.target_idx = getattr(train_data, "target_idx", args.target_idx)
        args.feature_cols = getattr(train_data, "feature_cols", [])
        args.output_indices = getattr(train_data, "output_indices", [])
        args.output_cols = getattr(train_data, "output_cols", [])
    args.content = load_content(args)
    return train_data, test_data, external_test_args


def canonical_group_key(source_file, range_bin, sea_state):
    source = str(source_file or "").strip().lower()
    try:
        range_value = round(float(range_bin), 8)
    except (TypeError, ValueError):
        range_value = None
    try:
        sea_value = round(float(sea_state), 8)
    except (TypeError, ValueError):
        sea_value = None
    return source, range_value, sea_value


def read_reference_samples(path):
    samples = []
    with path.open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        required = {
            "meta_source_file",
            "meta_range_bin",
            "meta_sea_state",
            "meta_split_local_index",
            "true_amplitude",
        }
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Reference curve is missing columns {sorted(missing)}: {path}")
        for row in reader:
            samples.append(
                {
                    "group_key": canonical_group_key(
                        row["meta_source_file"], row["meta_range_bin"], row["meta_sea_state"]
                    ),
                    "target_index": int(float(row["meta_split_local_index"])),
                    "old_true": float(row["true_amplitude"]),
                }
            )
    if not samples:
        raise RuntimeError(f"Reference curve contains no samples: {path}")
    return samples


def build_reference_loader(args, train_data, formal_test_data, external_test_args, reference_curve):
    reference_samples = read_reference_samples(reference_curve)
    full_args = copy.deepcopy(external_test_args if external_test_args is not None else args)
    full_args.radar_journal_split_mode = "all"
    full_args.num_workers = 0
    full_args.eval_batch_size = int(getattr(args, "eval_batch_size", args.batch_size))
    if hasattr(train_data, "get_scaler_state"):
        full_args.shared_scaler_state = train_data.get_scaler_state()
    full_data, _ = data_provider(full_args, "test")

    group_lookup = {}
    for group_id, meta in enumerate(full_data.data_meta):
        if meta.empty:
            continue
        row = meta.iloc[0]
        key = canonical_group_key(
            row.get("source_file", ""), row.get("range_bin", ""), row.get("sea_state", "")
        )
        if key in group_lookup:
            raise RuntimeError(f"Duplicate full-data group key {key} in {reference_curve}")
        group_lookup[key] = group_id

    samples_by_group = {}
    for sample in reference_samples:
        samples_by_group.setdefault(sample["group_key"], []).append(sample)
    original_split_mode = (
        str(getattr(external_test_args, "radar_journal_split_mode", "all"))
        if external_test_args is not None
        else str(getattr(args, "radar_journal_split_mode", "time"))
    ).lower()
    recovered_group_lengths = {}
    for group_key, group_samples in samples_by_group.items():
        group_id = group_lookup[group_key]
        targets = sorted(sample["target_index"] for sample in group_samples)
        border1 = targets[0] - int(args.seq_len)
        candidates = [targets[-1] + int(args.pred_len) + remainder for remainder in range(10)]
        if original_split_mode == "time":
            matching = []
            for candidate in candidates:
                train_count = int(candidate * float(args.radar_journal_train_ratio))
                val_count = int(candidate * float(args.radar_journal_val_ratio))
                if train_count + val_count == border1:
                    matching.append(candidate)
            if not matching:
                raise RuntimeError(
                    f"Cannot recover original time split for group={group_key}, border1={border1}, "
                    f"length_candidates={candidates}"
                )
            old_group_length = matching[0]
        else:
            if border1 != 0:
                raise RuntimeError(
                    f"Expected zero split boundary for split_mode={original_split_mode}, got {border1}"
                )
            old_group_length = candidates[0]
        if old_group_length > len(full_data.data_x[group_id]):
            raise RuntimeError(
                f"Recovered original group length {old_group_length} exceeds current length "
                f"{len(full_data.data_x[group_id])} for {group_key}"
            )
        recovered_group_lengths[group_key] = old_group_length

        meta = full_data.data_meta[group_id]
        raw_column = "pulse_index" if "pulse_index" in meta.columns else "sweep_index"
        raw_step = np.asarray(meta[raw_column].iloc[border1:old_group_length], dtype=np.float64)
        if not np.isfinite(raw_step).all():
            fallback = np.arange(border1, old_group_length, dtype=np.float64)
            raw_step = np.where(np.isfinite(raw_step), raw_step, fallback)
        position = np.arange(border1, old_group_length, dtype=np.float64) / float(
            max(old_group_length - 1, 1)
        )
        step_min = float(np.min(raw_step)) if raw_step.size else 0.0
        step_max = float(np.max(raw_step)) if raw_step.size else step_min
        step_norm = (raw_step - step_min) / max(step_max - step_min, 1.0)
        phase = 2.0 * np.pi * position
        split_marks = np.stack(
            [position, np.sin(phase), np.cos(phase), step_norm], axis=1
        ).astype(np.float32)
        rebuilt_marks = np.zeros((len(full_data.data_x[group_id]), 4), dtype=np.float32)
        rebuilt_marks[border1:old_group_length] = split_marks
        full_data.data_stamp[group_id] = rebuilt_marks

    index_map = []
    current_true = np.empty(len(reference_samples), dtype=np.float64)
    old_true = np.empty(len(reference_samples), dtype=np.float64)
    for row_index, sample in enumerate(reference_samples):
        if sample["group_key"] not in group_lookup:
            raise RuntimeError(
                f"Reference group {sample['group_key']} is absent from the current dataset: {reference_curve}"
            )
        group_id = group_lookup[sample["group_key"]]
        start = int(sample["target_index"]) - int(args.seq_len)
        if start < 0 or start + int(args.seq_len) + int(args.pred_len) > len(full_data.data_x[group_id]):
            raise RuntimeError(
                f"Reference window is unavailable: group={sample['group_key']} start={start} "
                f"group_length={len(full_data.data_x[group_id])}"
            )
        index_map.append((group_id, start))
        current_true[row_index] = float(full_data.data_y[group_id][start + int(args.seq_len), 0])
        old_true[row_index] = sample["old_true"]

    current_mean = float(np.mean(current_true))
    old_mean = float(np.mean(old_true))
    denominator = float(np.sum((current_true - current_mean) ** 2))
    if denominator <= 1e-20:
        raise RuntimeError(f"Cannot recover reference normalization from constant values: {reference_curve}")
    slope = float(np.sum((current_true - current_mean) * (old_true - old_mean)) / denominator)
    intercept = old_mean - slope * current_mean
    calibration_residual = old_true - (slope * current_true + intercept)
    calibration_max_abs = float(np.max(np.abs(calibration_residual)))
    calibration_rmse = float(np.sqrt(np.mean(calibration_residual**2)))
    if calibration_max_abs > 5e-5:
        raise RuntimeError(
            f"Reference normalization recovery failed for {reference_curve}: "
            f"max_abs={calibration_max_abs:.6g}, rmse={calibration_rmse:.6g}"
        )

    for group_id in range(len(full_data.data_x)):
        full_data.data_x[group_id] = (full_data.data_x[group_id] * slope + intercept).astype(np.float32)
        full_data.data_y[group_id] = (full_data.data_y[group_id] * slope + intercept).astype(np.float32)
    full_data.index_map = index_map
    loader = DataLoader(
        full_data,
        batch_size=full_args.eval_batch_size,
        shuffle=False,
        num_workers=0,
        drop_last=False,
    )
    alignment = {
        "current_formal_test_points": len(formal_test_data),
        "reference_test_points": len(reference_samples),
        "dropped_or_added_points": len(formal_test_data) - len(reference_samples),
        "normalization_slope": slope,
        "normalization_intercept": intercept,
        "normalization_calibration_max_abs": calibration_max_abs,
        "normalization_calibration_rmse": calibration_rmse,
        "recovered_group_count": len(recovered_group_lengths),
        "recovered_group_length_min": min(recovered_group_lengths.values()),
        "recovered_group_length_max": max(recovered_group_lengths.values()),
    }
    return full_data, loader, alignment


def collect_first_horizons(args, model, test_loader, device):
    pred_chunks = []
    true_chunks = []
    model.eval()
    with torch.inference_mode():
        for batch in test_loader:
            batch_x, batch_y, batch_x_mark, batch_y_mark = batch[:4]
            batch_x = batch_x.float().to(device)
            batch_y = batch_y.float().to(device)
            batch_x_mark = batch_x_mark.float().to(device)
            batch_y_mark = batch_y_mark.float().to(device)
            outputs = recursive_forecast(args, model, batch_x, batch_x_mark, batch_y_mark)
            target_y = select_future_target(args, batch_y, outputs.shape[1])
            limit = min(HORIZON_LIMIT, outputs.shape[1])
            pred_chunks.append(outputs[:, :limit, :].detach().float().cpu().numpy())
            true_chunks.append(target_y[:, :limit, :].detach().float().cpu().numpy())
    if not pred_chunks:
        raise RuntimeError("No test predictions were produced.")
    pred = np.concatenate(pred_chunks, axis=0)
    true = np.concatenate(true_chunks, axis=0)
    if pred.shape != true.shape or pred.shape[1] < HORIZON_LIMIT:
        raise RuntimeError(f"Unexpected prediction shape: pred={pred.shape}, true={true.shape}")
    return pred[:, :HORIZON_LIMIT, :], true[:, :HORIZON_LIMIT, :]


def _welch_shape_db(values):
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size < SPECTRAL_MIN_SEGMENT:
        return np.empty(0, dtype=np.float64)
    segment_length = min(SPECTRAL_MAX_SEGMENT, 1 << int(math.floor(math.log2(values.size))))
    if segment_length < SPECTRAL_MIN_SEGMENT:
        return np.empty(0, dtype=np.float64)
    step = max(segment_length // 2, 1)
    starts = np.arange(0, values.size - segment_length + 1, step, dtype=np.int64)
    if starts[-1] != values.size - segment_length:
        starts = np.append(starts, values.size - segment_length)
    window = np.hanning(segment_length)
    window_energy = max(float(np.sum(window**2)), np.finfo(np.float64).tiny)
    segments = np.lib.stride_tricks.sliding_window_view(values, segment_length)[starts]
    segments = segments - np.mean(segments, axis=1, keepdims=True)
    power = np.mean(np.abs(np.fft.rfft(segments * window, axis=1)) ** 2 / window_energy, axis=0)
    if power.size <= 1 or not np.isfinite(power).all():
        return np.empty(0, dtype=np.float64)
    power = power[1:]
    peak = float(np.max(power))
    if peak <= np.finfo(np.float64).tiny:
        return np.empty(0, dtype=np.float64)
    relative = power / peak
    floor = 10.0 ** (-SPECTRAL_DYNAMIC_RANGE_DB / 10.0)
    return 10.0 * np.log10(np.maximum(relative, floor))


def reference_metrics(pred, true, group_ids=None):
    pred = np.asarray(pred, dtype=float)
    true = np.asarray(true, dtype=float)
    if pred.ndim == 1:
        pred = pred.reshape(-1, 1)
        true = true.reshape(-1, 1)
    elif pred.ndim != 2:
        pred = pred.reshape(-1, pred.shape[-1])
        true = true.reshape(-1, true.shape[-1])
    if pred.shape != true.shape:
        raise ValueError(f"Shape mismatch: {pred.shape} vs {true.shape}")
    if group_ids is None:
        group_ids = np.zeros(pred.shape[0], dtype=np.int64)
    group_ids = np.asarray(group_ids, dtype=np.int64).reshape(-1)
    if group_ids.size != pred.shape[0]:
        raise ValueError(f"group_ids has {group_ids.size} entries for {pred.shape[0]} samples")

    channel_rows = []
    total_points = 0
    for channel in range(true.shape[1]):
        y_pred = pred[:, channel]
        y_true = true[:, channel]
        mask = np.isfinite(y_pred) & np.isfinite(y_true)
        y_pred = y_pred[mask]
        y_true = y_true[mask]
        if y_true.size == 0:
            continue
        total_points += int(y_true.size)
        error = y_pred - y_true
        mse = float(np.mean(error**2))
        valid_groups = group_ids[mask]
        covariance = 0.0
        true_energy = 0.0
        pred_energy = 0.0
        spectral_error_sum = 0.0
        spectral_weight_sum = 0.0
        for group_id in np.unique(valid_groups):
            selected = valid_groups == group_id
            group_true = y_true[selected]
            group_pred = y_pred[selected]
            centered_true = group_true - float(np.mean(group_true))
            centered_pred = group_pred - float(np.mean(group_pred))
            covariance += float(np.dot(centered_true, centered_pred))
            true_energy += float(np.dot(centered_true, centered_true))
            pred_energy += float(np.dot(centered_pred, centered_pred))
            true_spectrum = _welch_shape_db(group_true)
            pred_spectrum = _welch_shape_db(group_pred)
            spectrum_size = min(true_spectrum.size, pred_spectrum.size)
            if spectrum_size:
                weight = float(group_true.size)
                spectral_error_sum += weight * float(
                    np.mean(np.abs(true_spectrum[:spectrum_size] - pred_spectrum[:spectrum_size]))
                )
                spectral_weight_sum += weight
        pearson = (
            covariance / math.sqrt(true_energy * pred_energy)
            if true_energy > 1e-20 and pred_energy > 1e-20
            else float("nan")
        )
        spectral_mae = (
            spectral_error_sum / spectral_weight_sum
            if spectral_weight_sum > 0.0
            else float("nan")
        )
        channel_rows.append(
            {
                "mse": mse,
                "mae": float(np.mean(np.abs(error))),
                "rmse": math.sqrt(mse),
                "spectral_mae_db": spectral_mae,
                "pearson": pearson,
            }
        )
    if not channel_rows:
        raise RuntimeError("No finite prediction/target pairs were available.")
    return {
        metric: float(np.nanmean([row[metric] for row in channel_rows])) for metric in METRIC_COLUMNS
    } | {"num_points": total_points}


def base_row(spec):
    return {
        "task_number": spec["task_number"],
        "task": spec["task"],
        "output_group": spec["group"],
        "condition": spec["condition"],
        "model": spec["model"],
        "best_epoch": spec["best_epoch"],
        "inverse_scale": False,
        "run_id": spec["run_id"],
        "source_checkpoint": str(spec["checkpoint"].relative_to(PROJECT_ROOT)).replace("\\", "/"),
    }


def calculate_rows(spec, pred, true, group_ids=None):
    if group_ids is None:
        group_ids = np.zeros(pred.shape[0], dtype=np.int64)
    group_ids = np.asarray(group_ids, dtype=np.int64).reshape(-1)
    if group_ids.size != pred.shape[0]:
        raise ValueError("group_ids must align with the prediction sample axis")
    horizon_rows = []
    for index in range(HORIZON_LIMIT):
        metrics = reference_metrics(pred[:, index, :], true[:, index, :], group_ids)
        horizon_rows.append(
            base_row(spec)
            | {
                "horizon_index": index,
                "horizon_step": index + 1,
                "num_points": metrics.pop("num_points"),
            }
            | metrics
        )

    range_rows = []
    for range_end in RANGE_ENDS:
        range_pred = np.transpose(pred[:, :range_end, :], (1, 0, 2)).reshape(-1, pred.shape[-1])
        range_true = np.transpose(true[:, :range_end, :], (1, 0, 2)).reshape(-1, true.shape[-1])
        group_stride = int(np.max(group_ids)) + 1 if group_ids.size else 1
        range_groups = (
            group_ids[None, :] + np.arange(range_end, dtype=np.int64)[:, None] * group_stride
        ).reshape(-1)
        metrics = reference_metrics(range_pred, range_true, range_groups)
        range_rows.append(
            base_row(spec)
            | {
                "horizon_range": f"H1-{range_end}",
                "horizon_start": 1,
                "horizon_end": range_end,
                "horizon_count": range_end,
                "num_points": metrics.pop("num_points"),
            }
            | metrics
        )
    return horizon_rows, range_rows


def verify_selected_horizons(spec, horizon_rows, tolerance, spectral_tolerance):
    reference = read_json(spec["reference_summary"], [])
    expected_by_step = {int(row["horizon_step"]): row for row in reference}
    checks = []
    non_spectral_checks = []
    spectral_checks = []
    for step in (1, 32, 64):
        expected = expected_by_step.get(step)
        actual = horizon_rows[step - 1]
        if expected is None:
            raise RuntimeError(f"Reference summary lacks H{step}: {spec['reference_summary']}")
        for metric in ("mse", "mae", "rmse"):
            delta = abs(float(actual[metric]) - float(expected[metric]))
            checks.append(delta)
            allowed = spectral_tolerance if metric == "spectral_mae_db" else tolerance
            (spectral_checks if metric == "spectral_mae_db" else non_spectral_checks).append(delta)
            if delta > allowed:
                raise RuntimeError(
                    f"Verification failed for {spec['run_id']} H{step} {metric}: "
                    f"actual={actual[metric]:.12g}, expected={expected[metric]:.12g}, delta={delta:.3g}"
                )
    return {
        "max_abs_delta": max(checks, default=0.0),
        "max_non_spectral_abs_delta": max(non_spectral_checks, default=0.0),
        "max_spectral_abs_delta": max(spectral_checks, default=0.0),
    }


def record_sort_key(row):
    return (
        int(row["task_number"]),
        CONDITION_ORDER.get(row["condition"], 99),
        MODEL_ORDER.get(row["model"], 99),
        int(row.get("horizon_step", row.get("horizon_end", 0))),
    )


def replace_run_rows(existing, new_rows, run_id):
    return [row for row in existing if row.get("run_id") != run_id] + new_rows


def write_data_artifacts(horizon_rows, range_rows):
    horizon_rows.sort(key=record_sort_key)
    range_rows.sort(key=record_sort_key)
    write_json(OUTPUT_DIR / "horizon_1_64_metrics.json", horizon_rows)
    write_csv(OUTPUT_DIR / "horizon_1_64_metrics.csv", horizon_rows)
    write_json(OUTPUT_DIR / "horizon_ranges_metrics.json", range_rows)
    write_csv(OUTPUT_DIR / "horizon_ranges_metrics.csv", range_rows)


def fmt(value):
    return "NA" if value is None or not math.isfinite(float(value)) else f"{float(value):.6f}"


def grouped_rows(rows):
    groups = {}
    for row in rows:
        key = (row["task_number"], row["task"], row["condition"])
        groups.setdefault(key, []).append(row)
    return sorted(groups.items(), key=lambda item: (item[0][0], CONDITION_ORDER.get(item[0][2], 99)))


def best_values(rows):
    values = {}
    for metric in METRIC_COLUMNS:
        finite = [float(row[metric]) for row in rows if row.get(metric) is not None and math.isfinite(float(row[metric]))]
        if finite:
            values[metric] = min(finite) if metric in LOWER_IS_BETTER else max(finite)
    return values


def display_metric(row, metric, best):
    value = row.get(metric)
    rendered = fmt(value)
    if metric in best and value is not None and math.isclose(float(value), best[metric], rel_tol=0.0, abs_tol=5e-13):
        return f"**{rendered}**"
    return rendered


def write_range_report(range_rows, complete_run_count):
    lines = [
        "# RadarJournal H1-16 / H1-32 / H1-64 区间指标汇总",
        "",
        f"> 汇总范围：4 个任务、7 个实验条件、{complete_run_count} 个模型运行、{len(range_rows)} 条区间结果。生成日期：{date.today().isoformat()}。",
        "",
        "## 统计口径",
        "",
        "- 数据来自各运行的验证集最优 checkpoint，并在标准化尺度上重新执行完整测试集推理。",
        "- 以原始 H1 曲线 CSV 的样本元数据作为测试样本清单；当底层数据文件后来增加记录时，按 `source_file + range_bin + split_local_index` 恢复原样本集合，并重建实验当时的 scaler 与时间标记。",
        "- 对每个预测步 H1-H64，按参考文档的完整曲线口径分别计算 MSE、MAE、RMSE、`spectral_mae_db` 和 Pearson。",
        "- H1-N 的 MSE、MAE 和 RMSE 由前 N 个预测位置的全部有效误差直接计算；Pearson 先在独立序列内中心化后汇集协方差与方差项；`spectral_mae_db` 在各独立序列内计算 Welch 频谱形态误差后按有效样本数加权。",
        "- MSE、MAE、RMSE、`spectral_mae_db` 越低越好，Pearson 越高越好。数值保留 6 位小数，粗体表示同一任务、条件和 horizon 区间下最优模型。",
        "",
    ]
    for (task_number, task, condition), group in grouped_rows(range_rows):
        lines.extend([f"## {task}", "", f"### 条件：{condition}", ""])
        for range_end in RANGE_ENDS:
            selected = [row for row in group if int(row["horizon_end"]) == range_end]
            selected.sort(key=lambda row: MODEL_ORDER.get(row["model"], 99))
            best = best_values(selected)
            lines.extend(
                [
                    f"#### H1-{range_end}",
                    "",
                    "| 模型 | MSE | MAE | RMSE | spectral_mae_db | Pearson |",
                    "|---|---:|---:|---:|---:|---:|",
                ]
            )
            for row in selected:
                values = [display_metric(row, metric, best) for metric in METRIC_COLUMNS]
                lines.append(f"| {row['model']} | " + " | ".join(values) + " |")
            lines.append("")
    (OUTPUT_DIR / "horizon_ranges_summary.md").write_text("\n".join(lines), encoding="utf-8")


def write_horizon_report(horizon_rows, complete_run_count):
    lines = [
        "# RadarJournal H1-H64 逐 horizon 指标明细",
        "",
        f"> 汇总范围：4 个任务、7 个实验条件、{complete_run_count} 个模型运行、{len(horizon_rows)} 条逐 horizon 结果。生成日期：{date.today().isoformat()}。",
        "",
        "粗体表示同一任务、条件和 horizon 下的最优模型。指标方向与 `horizon_ranges_summary.md` 相同。",
        "",
    ]
    for (_, task, condition), group in grouped_rows(horizon_rows):
        lines.extend(
            [
                f"## {task}",
                "",
                f"### 条件：{condition}",
                "",
                "| 模型 | hidx | 预测步 | MSE | MAE | RMSE | spectral_mae_db | Pearson |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for step in range(1, HORIZON_LIMIT + 1):
            selected = [row for row in group if int(row["horizon_step"]) == step]
            selected.sort(key=lambda row: MODEL_ORDER.get(row["model"], 99))
            best = best_values(selected)
            for row in selected:
                values = [display_metric(row, metric, best) for metric in METRIC_COLUMNS]
                lines.append(
                    f"| {row['model']} | {step - 1} | {step} | " + " | ".join(values) + " |"
                )
        lines.append("")
    (OUTPUT_DIR / "horizon_1_64_details.md").write_text("\n".join(lines), encoding="utf-8")


def write_readme(run_count, horizon_rows, range_rows, validation_rows):
    max_delta = max((row["max_abs_delta"] for row in validation_rows), default=0.0)
    max_non_spectral_delta = max(
        (float(row.get("max_non_spectral_abs_delta") or 0.0) for row in validation_rows),
        default=0.0,
    )
    max_spectral_delta = max(
        (float(row.get("max_spectral_abs_delta") or 0.0) for row in validation_rows),
        default=0.0,
    )
    lines = [
        "# H1-H64 统计结果",
        "",
        f"本目录包含 4 个任务、7 个实验条件、{run_count} 个模型运行的前 64 步预测指标。",
        "",
        "## 文件",
        "",
        "- `horizon_ranges_summary.md`：H1-16、H1-32、H1-64 的论文式汇总表。",
        "- `horizon_1_64_details.md`：H1-H64 每个预测步的完整模型对比表。",
        "- `horizon_ranges_metrics.csv/json`：区间指标机器可读明细。",
        "- `horizon_1_64_metrics.csv/json`：逐 horizon 指标机器可读明细。",
        "- `validation_report.csv/json`：H1、H32、H64 与原始最佳 checkpoint 汇总 JSON 的复算一致性检查。",
        "",
        "## 完整性",
        "",
        f"- 逐 horizon 行数：{len(horizon_rows)}（期望 {run_count * HORIZON_LIMIT}）。",
        f"- 区间汇总行数：{len(range_rows)}（期望 {run_count * len(RANGE_ENDS)}）。",
        f"- 原始结果复算最大绝对差：{max_delta:.3g}。",
        f"- 普通指标最大绝对差：{max_non_spectral_delta:.3g}（校验阈值 `1e-3`）。",
        f"- `spectral_mae_db` 最大绝对差：{max_spectral_delta:.3g} dB（校验阈值 `0.1 dB`）。",
        "- 所有指标均为标准化尺度（`inverse_scale=false`）。",
        "- 原实验样本由各运行 H1 曲线 CSV 的元数据恢复；对后来扩充的数据源，不纳入新增样本。",
        "",
        "复算命令：",
        "",
        "```powershell",
        "& 'D:\\shilinfeng\\miniconda3\\envs\\torch22\\python.exe' scripts\\paper_scripts\\summarize_horizons_1_64.py",
        "```",
    ]
    (OUTPUT_DIR / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_reports(specs, horizon_rows, range_rows, validation_rows):
    complete_ids = {row["run_id"] for row in horizon_rows}
    write_range_report(range_rows, len(complete_ids))
    write_horizon_report(horizon_rows, len(complete_ids))
    write_json(OUTPUT_DIR / "validation_report.json", validation_rows)
    write_csv(OUTPUT_DIR / "validation_report.csv", validation_rows)
    write_readme(len(complete_ids), horizon_rows, range_rows, validation_rows)


def run():
    cli = parse_args()
    os.chdir(PROJECT_ROOT)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    model_allowlist = {item.strip().lower() for item in cli.models.split(",") if item.strip()}
    specs = load_run_specs(model_allowlist)
    if cli.run_id_contains.strip():
        token = cli.run_id_contains.strip().lower()
        specs = [spec for spec in specs if token in spec["run_id"].lower()]
    if not specs:
        raise RuntimeError("No experiment runs matched the requested selection.")

    horizon_json = OUTPUT_DIR / "horizon_1_64_metrics.json"
    range_json = OUTPUT_DIR / "horizon_ranges_metrics.json"
    validation_json = OUTPUT_DIR / "validation_report.json"
    horizon_rows = read_json(horizon_json, [])
    range_rows = read_json(range_json, [])
    validation_rows = read_json(validation_json, [])
    validation_by_id = {row.get("run_id"): row for row in validation_rows}
    complete_ids = {
        run_id
        for run_id in {row.get("run_id") for row in horizon_rows}
        if len([row for row in horizon_rows if row.get("run_id") == run_id]) == HORIZON_LIMIT
        and len([row for row in range_rows if row.get("run_id") == run_id]) == len(RANGE_ENDS)
        and validation_by_id.get(run_id, {}).get("status") == "pass"
    }
    selected = [spec for spec in specs if cli.force or spec["run_id"] not in complete_ids]
    if cli.limit > 0:
        selected = selected[: cli.limit]
    print(
        f"[Plan] matched={len(specs)} complete={len(complete_ids)} processing={len(selected)} device={cli.device}",
        flush=True,
    )

    device = torch.device(cli.device)
    for run_index, spec in enumerate(selected, start=1):
        print(
            f"[Run {run_index}/{len(selected)}] task={spec['task_number']} condition={spec['condition']} "
            f"model={spec['model']} epoch={spec['best_epoch']}",
            flush=True,
        )
        train_data, formal_test_data, external_test_args = prepare_args_and_data(spec["args"])
        test_data, test_loader, alignment = build_reference_loader(
            spec["args"],
            train_data,
            formal_test_data,
            external_test_args,
            spec["reference_h1_curve"],
        )
        model = build_model(spec["args"]).to(device)
        state = torch.load(str(spec["checkpoint"]), map_location=device)
        model.load_state_dict(state)
        pred, true = collect_first_horizons(spec["args"], model, test_loader, device)
        group_ids = np.asarray([group_id for group_id, _ in test_data.index_map], dtype=np.int64)
        new_horizon_rows, new_range_rows = calculate_rows(spec, pred, true, group_ids)
        verification = verify_selected_horizons(
            spec,
            new_horizon_rows,
            cli.verify_tolerance,
            cli.verify_spectral_tolerance,
        )
        validation_row = {
            "run_id": spec["run_id"],
            "task_number": spec["task_number"],
            "condition": spec["condition"],
            "model": spec["model"],
            "checked_horizons": "H1,H32,H64",
            "checked_metrics": "mse,mae,rmse",
            "diagnostic_metric_protocol": (
                "Pearson is pooled after within-sequence centering; PSD-MAE is sample-weighted "
                "within-sequence Welch spectral-shape error with a 40 dB floor"
            ),
            **verification,
            "tolerance": cli.verify_tolerance,
            "spectral_tolerance": cli.verify_spectral_tolerance,
            "status": "pass",
        } | alignment
        horizon_rows = replace_run_rows(horizon_rows, new_horizon_rows, spec["run_id"])
        range_rows = replace_run_rows(range_rows, new_range_rows, spec["run_id"])
        validation_rows = replace_run_rows(validation_rows, [validation_row], spec["run_id"])
        write_data_artifacts(horizon_rows, range_rows)
        write_json(OUTPUT_DIR / "validation_report.json", validation_rows)
        write_csv(OUTPUT_DIR / "validation_report.csv", validation_rows)
        print(
            f"  points_per_horizon={new_horizon_rows[0]['num_points']} "
            f"verification_max_delta={verification['max_abs_delta']:.3g}",
            flush=True,
        )
        del model, pred, true
        if device.type == "cuda":
            torch.cuda.empty_cache()

    write_data_artifacts(horizon_rows, range_rows)
    validation_rows.sort(key=record_sort_key)
    write_reports(specs, horizon_rows, range_rows, validation_rows)
    expected_runs = len(specs)
    actual_runs = len({row["run_id"] for row in horizon_rows})
    print(
        f"[Done] total_runs={actual_runs} selected_specs={expected_runs} horizon_rows={len(horizon_rows)} "
        f"range_rows={len(range_rows)} output={OUTPUT_DIR}",
        flush=True,
    )


if __name__ == "__main__":
    run()

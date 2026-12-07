"""Evaluate Task-2/Task-4 forecast-residual detectors on SDRDSP target cells."""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score


DETECT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = DETECT_DIR.parent
SOURCE_SCRIPT_DIR = PROJECT_ROOT / "scripts"
for entry in (str(PROJECT_ROOT), str(SOURCE_SCRIPT_DIR), str(DETECT_DIR)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

from detection_protocol import (  # noqa: E402
    add_identity,
    aggregate_file_metrics,
    evaluate_file_scores,
    sha256_file,
    write_csv,
    write_json,
)
from method.V21.config import ModelConfig  # noqa: E402
from method.V21.model import SeaClutterV21  # noqa: E402
from radar_detection_runner import (  # noqa: E402
    _load_model,
    experiment_condition,
    infer_cache_file,
    load_source_task,
    source_runs,
)
from radar_journal_lstm_os_runner import (  # noqa: E402
    _checkpoint_complete,
    _meta_for_sea_state,
    _read_json,
    _target_states,
    _training_scaler,
    load_radar_cache,
    prepare_radar_journal_target_cache,
)
from traditional_os_cfar import OSCFARConfig, os_cfar_log_scores_for_cuts  # noqa: E402
from utils.config_args import parse_main_args  # noqa: E402


PROTOCOL_VERSION = "sdrdsp_target_cell_old_task5_protocol_v6_fixed_legacy_os_geometry"
PFA_VALUES = (1e-4, 1e-3, 1e-2)
CALIBRATION_FRACTION = 0.20
DETECTION_STRIDE = 10
REFERENCE_PRED_LEN = 512
SEED = 2026
BOOTSTRAP_REPETITIONS = 1000
BOOTSTRAP_BLOCK_LENGTH = 256
TARGET_EXEMPLAR_STRIDE = 10
# Preserve the Task-5 detector geometry.  It also fixes the exterior cells used
# to interpolate a target-bin's clutter-only history for every forecast model.
LEGACY_TASK5_OS_CFAR_CONFIG = OSCFARConfig(
    guard_cells=14,
    reference_cells_each_side=24,
    order_quantile=0.625,
)
MODEL_ORDER = (
    "AR",
    "DLinear",
    "LSTM",
    "Autoformer",
    "iTransformer",
    "TimeMixer",
    "TimeXer",
    "S2IPLLM",
)
SEAPAL_RUNS = {
    "radar_journal_cross_sea_state_ss45": {
        "train_ss4_test_ss5": "task2_v21_sea4_to_sea5_t64_p64_bs62_seed2026",
        "train_ss5_test_ss4": "task2_v21_sea5_to_sea4_t64_p64_bs62_seed2026",
    },
    "radar_journal_few_shot_ss45_3settings": {
        "ss4": "task4_v21_sea4_t64_p64_bs62_seed2026",
        "ss5": "task4_v21_sea5_t64_p64_bs62_seed2026",
        "ss4_5": "task4_v21_sea4_5_t64_p64_bs62_seed2026",
    },
}
V21_ROOT = PROJECT_ROOT / "method" / "V21" / "outputs" / "formal_t64_p64_bs62_seed2026"


def _flatten_cache(arrays: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    pulse_count, bin_count = np.asarray(arrays["clean"]).shape
    return {
        "clean": np.asarray(arrays["clean"], dtype=np.float32).T.reshape(-1),
        "raw": np.asarray(arrays["raw"], dtype=np.float32).T.reshape(-1),
        "sweeps": np.tile(np.arange(pulse_count, dtype=np.int64), bin_count),
        "bins": np.asarray(arrays["bins"], dtype=np.int16),
        "offsets": np.arange(bin_count + 1, dtype=np.int64) * pulse_count,
    }


def _evaluate_source_scores(scores, bin_ids, positions, arrays, seed: int) -> list[dict[str, object]]:
    """Apply the old Task-5 chronological calibration protocol to one source file."""
    return evaluate_file_scores(
        scores=np.asarray(scores, dtype=np.float32).reshape(1, -1),
        horizons=(0,),
        bin_ids=np.asarray(bin_ids, dtype=np.int64),
        target_times=np.asarray(positions, dtype=np.int64).reshape(1, -1),
        bins=np.asarray(arrays["bins"]),
        primary_bins=np.asarray(arrays["target_bins"]),
        affected_bins=np.asarray(arrays["target_bins"]),
        calibration_cut=int(np.asarray(arrays["raw"]).shape[0] * CALIBRATION_FRACTION),
        pfa_values=PFA_VALUES,
        bootstrap_repetitions=BOOTSTRAP_REPETITIONS,
        block_length=BOOTSTRAP_BLOCK_LENGTH,
        seed=seed,
    )


def _aggregate_source_rows(
    source_rows: list[dict[str, object]], identity: dict[str, object], seed: int
) -> list[dict[str, object]]:
    rows = add_identity(
        aggregate_file_metrics(source_rows, BOOTSTRAP_REPETITIONS, seed),
        {
            **identity,
            "dataset": "SDRDSP",
            "target_source": "official target_bin_ranges",
        },
    )
    for row in rows:
        matching = [
            item
            for item in source_rows
            if int(item["horizon_index"]) == int(row["horizon_index"])
            and math.isclose(float(item["requested_pfa"]), float(row["requested_pfa"]))
        ]
        row["calibration_count"] = sum(int(item["calibration_count"]) for item in matching)
        row["calibration_false_alarms"] = sum(int(item["calibration_false_alarms"]) for item in matching)
        row["false_alarms"] = sum(int(item["false_alarms"]) for item in matching)
        row["detections"] = sum(int(item["detections"]) for item in matching)
        # A combined SS4+SS5 condition has one independently calibrated threshold per source.
        row["threshold"] = matching[0]["threshold"] if len(matching) == 1 else None
        row["threshold_rank"] = matching[0]["threshold_rank"] if len(matching) == 1 else None
    return rows


def _scr_add(observation, prediction, mask, totals) -> None:
    cut = np.square(np.maximum(np.asarray(observation)[mask].astype(np.float64), 1e-12))
    clutter = np.square(np.maximum(np.asarray(prediction)[mask].astype(np.float64), 1e-12))
    totals[0] += float(np.maximum(cut - clutter, 0.0).sum())
    totals[1] += float(clutter.sum())
    totals[2] += int(mask.sum())


def _scr_value(totals) -> float:
    return float(10.0 * np.log10(max(totals[0], 1e-12) / max(totals[1], 1e-12)))


def _evaluation_target_mask(arrays, bin_ids, positions) -> np.ndarray:
    bins = np.asarray(arrays["bins"])[np.asarray(bin_ids, dtype=np.int64)]
    cut = int(np.asarray(arrays["raw"]).shape[0] * CALIBRATION_FRACTION)
    return (np.asarray(positions) >= cut) & np.isin(bins, arrays["target_bins"])


def _reference_coordinates(pulse_count: int, bin_count: int) -> tuple[np.ndarray, np.ndarray]:
    starts = np.arange(
        0,
        int(pulse_count) - 64 - REFERENCE_PRED_LEN + 1,
        DETECTION_STRIDE,
        dtype=np.int64,
    )
    bin_ids = np.repeat(np.arange(int(bin_count), dtype=np.int16), starts.size)
    positions = np.tile(starts, int(bin_count)) + 64
    return bin_ids, positions


def _baseline_scores(model, args, arrays, data_min, data_range, batch_size, device):
    scores, bin_ids, _, positions, epsilon = infer_cache_file(
        model,
        args,
        _flatten_cache(arrays),
        {"data_min": data_min, "data_range": data_range},
        (0,),
        batch_size,
        device,
        DETECTION_STRIDE,
    )
    expected_bins, expected_positions = _reference_coordinates(*np.asarray(arrays["clean"]).shape)
    if not np.array_equal(bin_ids, expected_bins) or not np.array_equal(positions[0], expected_positions):
        raise RuntimeError("Baseline and old Task-5 reference detection coordinates differ")
    return scores[0], bin_ids, positions[0], epsilon


def _runtime_batch_size(model_name: str, requested: int) -> int:
    if model_name in {"AR", "DLinear"}:
        return max(int(requested), 4096)
    if model_name == "LSTM":
        return max(int(requested), 1024)
    if model_name == "S2IPLLM":
        return max(int(requested), 1024)
    return int(requested)


def _model_config(configuration: dict[str, object]) -> ModelConfig:
    values = dict(configuration["config"]["ModelConfig"])
    values["texture_scales"] = tuple(values["texture_scales"])
    values["complex_lags"] = tuple(values["complex_lags"])
    values["llm_path"] = str(PROJECT_ROOT / "hf" / "gpt2")
    result = ModelConfig(**values)
    result.validate()
    return result


def _load_seapal(run_name: str, device, dtype=None):
    import torch

    run_dir = V21_ROOT / run_name
    configuration = _read_json(run_dir / "configuration.json")
    checkpoint_path = run_dir / "checkpoints" / "best_mse.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = SeaClutterV21(_model_config(configuration), legacy_query_gating=True)
    model.load_state_dict(checkpoint["model"], strict=True)
    model.to(device=device, dtype=dtype or torch.float32).eval()
    return model, configuration, checkpoint, checkpoint_path


def _metadata_by_bin(bins: np.ndarray, metadata: dict[str, object]) -> np.ndarray:
    values = np.zeros((bins.size, 14), dtype=np.float32)
    values[:, 0] = bins.astype(np.float32) * float(metadata["range_resolution_m"]) / 5000.0
    values[:, 1] = float(metadata["sea_state"]) / 5.0
    values[:, 2] = float(metadata.get("wind_speed_mps", 0.0)) / 30.0
    values[:, 3] = float(metadata.get("effective_wave_height_m", 0.0)) / 5.0
    values[:, 4] = 1.0
    values[:, 12:14] = 1.0
    return values


def _seapal_scores(model, configuration, arrays, metadata, batch_size, device):
    import torch

    seq_len = int(configuration["config"]["DataConfig"]["context_len"])
    pred_len = int(configuration["config"]["DataConfig"]["pred_len"])
    if (seq_len, pred_len) != (64, 64):
        raise ValueError(f"SeaPAL-Gated detection requires 64->64, found {seq_len}->{pred_len}")
    pulse_count, bin_count = np.asarray(arrays["clean"]).shape
    bin_ids, positions = _reference_coordinates(pulse_count, bin_count)
    start_ids = positions - seq_len
    offsets = np.arange(seq_len, dtype=np.int64)
    affines = np.asarray(configuration["data"]["train"]["physical_feature_affines"], dtype=np.float32)
    if affines.shape != (3, 2):
        raise ValueError(f"Unexpected SeaPAL-Gated feature affines: {affines.shape}")
    metadata_values = _metadata_by_bin(np.asarray(arrays["bins"]), metadata)
    observations = np.asarray(arrays["raw"])[positions, bin_ids.astype(np.int64)]
    predictions = np.empty(start_ids.size, dtype=np.float32)
    clean_real = np.asarray(arrays["clean_real"], dtype=np.float32)
    clean_imag = np.asarray(arrays["clean_imag"], dtype=np.float32)
    clean_amp = np.asarray(arrays["clean"], dtype=np.float32)
    model_dtype = next(parameter for parameter in model.parameters() if parameter.is_floating_point()).dtype
    with torch.inference_mode():
        for lower in range(0, start_ids.size, batch_size):
            upper = min(lower + batch_size, start_ids.size)
            sample_indices = start_ids[lower:upper, None] + offsets[None, :]
            sample_bins = bin_ids[lower:upper].astype(np.int64, copy=False)
            physical = np.stack(
                (
                    clean_real[sample_indices, sample_bins[:, None]],
                    clean_imag[sample_indices, sample_bins[:, None]],
                    clean_amp[sample_indices, sample_bins[:, None]],
                ),
                axis=-1,
            )
            normalized = physical * affines[None, None, :, 0] + affines[None, None, :, 1]
            output = model(
                torch.from_numpy(normalized).to(device=device, dtype=model_dtype),
                torch.from_numpy(metadata_values[sample_bins]).to(device=device, dtype=model_dtype),
                torch.from_numpy(np.broadcast_to(affines, (upper - lower, 3, 2)).copy()).to(
                    device=device, dtype=model_dtype
                ),
            )
            predictions[lower:upper] = output["raw_prediction"][:, 0].detach().float().cpu().numpy()
    epsilon = max(float(np.median(clean_amp)) * 1e-6, 1e-12)
    scores = np.log(np.maximum(observations, epsilon)) - np.log(np.maximum(predictions, epsilon))
    return scores, bin_ids, positions, predictions, observations, epsilon


def _target_exemplar_coordinates(
    arrays_by_state: dict[int, dict[str, np.ndarray]],
    states: list[int] | tuple[int, ...],
    bank_size: int,
    seq_len: int,
    pred_len: int,
    stride: int = TARGET_EXEMPLAR_STRIDE,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Choose deterministic target-domain H0 windows before the evaluation cut."""
    candidates: list[tuple[int, int, int, int]] = []
    group_keys: list[tuple[int, int]] = []
    for sea_state in states:
        arrays = arrays_by_state[int(sea_state)]
        pulse_count = int(np.asarray(arrays["clean"]).shape[0])
        cutoff = int(pulse_count * CALIBRATION_FRACTION)
        starts = np.arange(0, cutoff - seq_len - pred_len + 1, stride, dtype=np.int64)
        bins = np.asarray(arrays["bins"], dtype=np.int64)
        target_bins = np.asarray(arrays["target_bins"], dtype=np.int64)
        h0_indices = np.flatnonzero(~np.isin(bins, target_bins))
        for bin_index in h0_indices.tolist():
            group_keys.append((int(sea_state), int(bins[bin_index])))
            group_index = len(group_keys) - 1
            candidates.extend(
                (int(sea_state), int(bin_index), int(start), group_index) for start in starts.tolist()
            )
    if len(candidates) < bank_size or not group_keys:
        raise RuntimeError(
            f"Target-domain exemplar bank has insufficient H0 windows: "
            f"available={len(candidates)}, requested={bank_size}"
        )

    # Equal allocation across target sea-state/range-bin groups keeps the bank
    # representative while avoiding dependence on file length or bin ordering.
    base, remainder = divmod(int(bank_size), len(group_keys))
    selected: list[tuple[int, int, int, int]] = []
    for group_index in range(len(group_keys)):
        group = [item for item in candidates if item[3] == group_index]
        count = base + int(group_index < remainder)
        offsets = np.linspace(0, len(group) - 1, count, dtype=np.int64)
        selected.extend(group[int(offset)] for offset in offsets.tolist())
    selected.sort(key=lambda item: (item[0], item[1], item[2]))
    return (
        np.asarray([item[0] for item in selected], dtype=np.int64),
        np.asarray([item[1] for item in selected], dtype=np.int64),
        np.asarray([item[2] for item in selected], dtype=np.int64),
        np.asarray([item[3] for item in selected], dtype=np.int64),
    )


def _install_target_exemplar_bank(
    model,
    configuration: dict[str, object],
    arrays_by_state: dict[int, dict[str, np.ndarray]],
    metadata_by_state: dict[int, dict[str, object]],
    states: list[int] | tuple[int, ...],
    device,
) -> dict[str, object]:
    """Install a target-domain, calibration-only exemplar bank for detection."""
    import torch

    seq_len = int(configuration["config"]["DataConfig"]["context_len"])
    pred_len = int(configuration["config"]["DataConfig"]["pred_len"])
    if (seq_len, pred_len) != (64, 64):
        raise ValueError(f"Target exemplar bank requires 64->64, found {seq_len}->{pred_len}")
    affines = np.asarray(configuration["data"]["train"]["physical_feature_affines"], dtype=np.float32)
    if affines.shape != (3, 2):
        raise ValueError(f"Unexpected SeaPAL-Gated feature affines: {affines.shape}")
    bank_states, bank_bins, starts, groups = _target_exemplar_coordinates(
        arrays_by_state, states, model.config.exemplar_bank_size, seq_len, pred_len
    )
    offsets = np.arange(seq_len, dtype=np.int64)
    future_offsets = np.arange(pred_len, dtype=np.int64)
    histories = []
    futures = []
    metadata_values = []
    for sea_state, bin_index, start in zip(bank_states, bank_bins, starts):
        arrays = arrays_by_state[int(sea_state)]
        histories.append(
            np.stack(
                (
                    np.asarray(arrays["clean_real"])[start + offsets, bin_index],
                    np.asarray(arrays["clean_imag"])[start + offsets, bin_index],
                    np.asarray(arrays["clean"])[start + offsets, bin_index],
                ),
                axis=-1,
            )
        )
        futures.append(np.asarray(arrays["clean"])[start + seq_len + future_offsets, bin_index])
        metadata_values.append(
            _metadata_by_bin(np.asarray(arrays["bins"]), metadata_by_state[int(sea_state)])[bin_index]
        )
    physical = np.asarray(histories, dtype=np.float32)
    normalized = physical * affines[None, None, :, 0] + affines[None, None, :, 1]
    target_amplitude = np.asarray(futures, dtype=np.float32)
    batch_affines = np.broadcast_to(affines, (normalized.shape[0], 3, 2)).copy()
    model_dtype = next(parameter for parameter in model.parameters() if parameter.is_floating_point()).dtype
    with torch.inference_mode():
        x = torch.from_numpy(normalized).to(device=device, dtype=model_dtype)
        affine_tensor = torch.from_numpy(batch_affines).to(device=device, dtype=model_dtype)
        coordinates, physics, _, patches = model.physical_inputs(x, affine_tensor)
        anchor = coordinates["amplitude"].mean(dim=1, keepdim=True).clamp_min(1e-7)
        target_log = torch.log(
            torch.from_numpy(target_amplitude).to(device=device, dtype=model_dtype).clamp_min(1e-7) / anchor
        )
        bound = float(model.config.output_shrinkage * model.config.texture_log_limit)
        target_log = target_log.clamp(-bound, bound)
        basis = model.forecast_basis.to(device=device, dtype=model_dtype)
        coefficients = target_log.to(dtype=basis.dtype) @ basis / float(basis.shape[0])
        model.install_exemplar_bank(
            patches,
            physics,
            torch.from_numpy(np.asarray(metadata_values, dtype=np.float32)).to(device=device, dtype=model_dtype),
            coefficients,
            torch.arange(normalized.shape[0], device=device, dtype=torch.long),
            torch.from_numpy(groups).to(device=device, dtype=torch.long),
        )
    return {
        "source": "target-domain SDRDSP H0 calibration windows",
        "states": [int(value) for value in states],
        "size": int(normalized.shape[0]),
        "history_length": seq_len,
        "outcome_length": pred_len,
        "stride": TARGET_EXEMPLAR_STRIDE,
        "calibration_fraction": CALIBRATION_FRACTION,
        "uses_evaluation_segment": False,
        "uses_target_domain_history": True,
        "uses_target_domain_future_within_calibration": True,
        "target_groups": int(np.unique(groups).size),
    }


def _load_calibration_profiles(metadata_paths: list[Path]):
    import h5py

    profiles = []
    for metadata_path in metadata_paths:
        metadata = _read_json(metadata_path)
        mat_path = PROJECT_ROOT / str(metadata["mat_path"]).replace("\\", "/")
        with h5py.File(mat_path, "r") as handle:
            dataset = handle[str(metadata.get("variable", "amplitude_complex_T1"))]
            limit = int(dataset.shape[1] * CALIBRATION_FRACTION)
            pulse_indices = np.arange(0, limit, 64, dtype=np.int64)
            raw = dataset[:, pulse_indices]
        complex_values = raw["real"].astype(np.float32) + 1j * raw["imag"].astype(np.float32)
        profiles.append(
            (
                np.abs(complex_values).T.astype(np.float32),
                np.asarray(metadata["task2_task4_range_bins"], dtype=np.int16),
                np.concatenate(
                    [np.arange(int(a), int(b) + 1, dtype=np.int16) for a, b in metadata["target_bin_ranges"]]
                ),
            )
        )
    return profiles


def _tune_os_cfar(metadata_paths: list[Path]):
    profiles = _load_calibration_profiles(metadata_paths)
    best = None
    for guard in (0, 1, 2, 3):
        for references in (2, 4, 6, 8):
            for quantile in (0.50, 0.625, 0.75, 0.875):
                config = OSCFARConfig(guard, references, quantile)
                h0_parts, h1_parts = [], []
                for profile, h0_bins, target_bins in profiles:
                    eval_bins = np.concatenate((h0_bins, target_bins))
                    scores = os_cfar_log_scores_for_cuts(profile, eval_bins, config)
                    h0_parts.append(scores[:, : h0_bins.size].reshape(-1))
                    h1_parts.append(scores[:, h0_bins.size :].reshape(-1))
                h0, h1 = np.concatenate(h0_parts), np.concatenate(h1_parts)
                finite0, finite1 = h0[np.isfinite(h0)], h1[np.isfinite(h1)]
                labels = np.concatenate((np.zeros(finite0.size), np.ones(finite1.size)))
                values = np.concatenate((finite0, finite1))
                objective = (
                    float(roc_auc_score(labels, values, max_fpr=0.01)),
                    float(roc_auc_score(labels, values)),
                    -guard,
                    -references,
                )
                if best is None or objective > best[0]:
                    best = (objective, config)
    if best is None:
        raise RuntimeError("OS-CFAR calibration produced no valid candidate")
    return best[1], best[0]


def _load_or_tune_os_cfar(output_root: Path, metadata_paths: list[Path]):
    calibration_path = output_root / "os_cfar_calibration.json"
    if calibration_path.exists():
        payload = _read_json(calibration_path)
        selected = payload.get("selected", {})
        if payload.get("dataset") == "SDRDSP" and {
            "guard_cells",
            "reference_cells_each_side",
            "order_quantile",
        }.issubset(selected):
            config = OSCFARConfig(**selected)
            objective = payload.get("objective", {})
            return config, (
                float(objective.get("pAUC@0.01", float("nan"))),
                float(objective.get("ROC-AUC", float("nan"))),
                -config.guard_cells,
                -config.reference_cells_each_side,
            )
    return _tune_os_cfar(metadata_paths)


def _load_or_prepare_target_cache(
    metadata_path: Path,
    cache_dir: Path,
    cfar_config: OSCFARConfig,
    chunk_size: int,
    rebuild: bool,
) -> dict[str, object]:
    manifest_path = cache_dir / f"{metadata_path.stem}_radar_target.json"
    if not rebuild and manifest_path.exists():
        manifest = _read_json(manifest_path)
        signature = manifest.get("source_signature", {})
        expected_cfar = {
            "guard_cells": cfar_config.guard_cells,
            "reference_cells_each_side": cfar_config.reference_cells_each_side,
            "order_quantile": cfar_config.order_quantile,
        }
        cache_path = cache_dir / str(manifest.get("cache_file", ""))
        if (
            manifest.get("dataset") == "SDRDSP"
            and Path(str(manifest.get("metadata_path", ""))).resolve() == metadata_path.resolve()
            and signature.get("cfar") == expected_cfar
            and cache_path.is_file()
            and cache_path.stat().st_size > 0
        ):
            return manifest
    return prepare_radar_journal_target_cache(
        metadata_path,
        cache_dir,
        cfar_config,
        chunk_size,
        rebuild=rebuild,
    )


def _rank_rows(rows: list[dict[str, object]]) -> None:
    conditions = sorted({str(row["condition"]) for row in rows})
    for condition in conditions:
        for pfa in PFA_VALUES:
            selected = [
                row
                for row in rows
                if str(row["condition"]) == condition and math.isclose(float(row["requested_pfa"]), pfa)
            ]
            selected.sort(
                key=lambda row: (
                    -float(row["micro_pd"]),
                    -float(row["sample_weighted_roc_auc"]),
                    str(row["model"]),
                )
            )
            for rank, row in enumerate(selected, 1):
                row["pd_rank_within_condition_and_pfa"] = rank


def _validate_complete_method_table(rows: list[dict[str, object]], group_name: str) -> None:
    expected_models = set(MODEL_ORDER) | {"SeaPAL-Gated†", "OS-CFAR"}
    expected_conditions = set(SEAPAL_RUNS[group_name])
    conditions = {str(row.get("condition")) for row in rows}
    if conditions != expected_conditions:
        raise RuntimeError(f"Incomplete conditions before finalization: {conditions} vs {expected_conditions}")
    for condition in expected_conditions:
        selected = [row for row in rows if str(row.get("condition")) == condition]
        models = {str(row.get("model")) for row in selected}
        if models != expected_models:
            raise RuntimeError(f"Incomplete model set for {condition}: {models} vs {expected_models}")
        for model_name in expected_models:
            method_rows = [row for row in selected if str(row.get("model")) == model_name]
            pfa_values = {float(row["requested_pfa"]) for row in method_rows}
            if len(method_rows) != len(PFA_VALUES) or pfa_values != set(PFA_VALUES):
                raise RuntimeError(f"Incomplete PFA rows for {condition}/{model_name}")
        os_rows = [row for row in selected if str(row.get("model")) == "OS-CFAR"]
        if any(
            int(row["os_guard_cells"]) != LEGACY_TASK5_OS_CFAR_CONFIG.guard_cells
            or int(row["os_reference_cells_each_side"])
            != LEGACY_TASK5_OS_CFAR_CONFIG.reference_cells_each_side
            or not math.isclose(float(row["os_order_quantile"]), LEGACY_TASK5_OS_CFAR_CONFIG.order_quantile)
            for row in os_rows
        ):
            raise RuntimeError(f"OS-CFAR geometry is not the fixed legacy Task-5 configuration for {condition}")


def build_cli(source_script_name: str):
    parser = argparse.ArgumentParser(description="Run all SDRDSP target-cell detection models")
    parser.set_defaults(source_script=source_script_name)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output-root", type=Path, default=DETECT_DIR / "lstm_os_results")
    parser.add_argument("--cache-dir", type=Path, default=DETECT_DIR / "cache" / "radar_journal_target")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seapal-batch-size", type=int, default=62)
    parser.add_argument("--seapal-dtype", choices=("fp32", "fp16"), default="fp32")
    parser.add_argument("--raw-chunk-size", type=int, default=4096)
    parser.add_argument("--rebuild-cache", action="store_true")
    parser.add_argument(
        "--baseline-models",
        nargs="+",
        choices=MODEL_ORDER,
        help="Recompute only these forecast baselines; use with --merge-existing for resumable full tables.",
    )
    parser.add_argument("--skip-seapal", action="store_true")
    parser.add_argument("--skip-os-cfar", action="store_true")
    parser.add_argument("--skip-baselines", action="store_true")
    parser.add_argument("--merge-existing", action="store_true")
    parser.add_argument(
        "--conditions",
        nargs="+",
        help="Recompute only these named experimental conditions; used for resumable method batches.",
    )
    parser.add_argument(
        "--finalize",
        action="store_true",
        help="Require a complete 10-method table after merging the current method batch.",
    )
    parser.add_argument(
        "--seapal-only",
        action="store_true",
        help="Recompute SeaPAL and merge it with the existing baseline result rows.",
    )
    return parser


def run_task(source_script_name: str, argv: list[str] | None = None) -> int:
    import torch
    import radar_experiment_runner as source_runner

    cli = build_cli(source_script_name).parse_args(argv)
    source_path, task_module = load_source_task(source_script_name)
    task_name = source_path.stem
    group_name = str(task_module.GROUP_NAME)
    specs = [spec for spec in source_runs(task_module) if str(spec.get("model")) in MODEL_ORDER]
    available_conditions = set(SEAPAL_RUNS[group_name])
    selected_conditions = set(cli.conditions or available_conditions)
    unknown_conditions = selected_conditions - available_conditions
    if unknown_conditions:
        raise ValueError(f"Unknown conditions for {group_name}: {sorted(unknown_conditions)}")
    device = torch.device(cli.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA device is unavailable: {device}")

    metadata_paths = [_meta_for_sea_state(4), _meta_for_sea_state(5)]
    # The SDRDSP replacement must retain the prior Task-5 protocol.  Do not
    # select an OS-CFAR geometry against labeled target-domain calibration data.
    os_config = LEGACY_TASK5_OS_CFAR_CONFIG
    manifests = {
        state: _load_or_prepare_target_cache(
            _meta_for_sea_state(state),
            cli.cache_dir,
            os_config,
            cli.raw_chunk_size,
            rebuild=cli.rebuild_cache,
        )
        for state in (4, 5)
    }
    arrays_by_state = {state: load_radar_cache(cli.cache_dir, manifest) for state, manifest in manifests.items()}
    metadata_by_state = {state: _read_json(_meta_for_sea_state(state)) for state in (4, 5)}
    seapal_dtype = torch.float16 if cli.seapal_dtype == "fp16" else torch.float32
    rows: list[dict[str, object]] = []
    per_source_rows: list[dict[str, object]] = []

    selected_baselines = set(cli.baseline_models or MODEL_ORDER)
    baseline_specs = () if cli.seapal_only or cli.skip_baselines else [
        spec
        for spec in specs
        if str(spec.get("model")) in selected_baselines
        and experiment_condition(spec) in selected_conditions
    ]
    for spec_index, spec in enumerate(baseline_specs):
        args = parse_main_args(source_runner.run_cli_args(task_module.COMMON_ARGS, source_runner.DEEP_TRAIN_ARGS, spec))
        result_dir = source_runner.result_dir_for_run(args, 0)
        checkpoint, state_info = _checkpoint_complete(result_dir, args)
        states = _target_states(task_name, spec, args)
        data_min, data_range = _training_scaler(args)
        model = _load_model(args, checkpoint, device)
        identity = {
            "condition": experiment_condition(spec),
            "model": str(args.model),
            "model_comment": str(args.model_comment),
            "run_index": 0,
            "detector": "H1 forecast residual",
        }
        source_metric_rows, totals = [], [0.0, 0.0, 0]
        try:
            for source_index, sea_state in enumerate(states):
                arrays = arrays_by_state[sea_state]
                runtime_batch = _runtime_batch_size(str(args.model), cli.batch_size)
                scores, bin_ids, positions, epsilon = _baseline_scores(
                    model, args, arrays, data_min, data_range, runtime_batch, device
                )
                evaluated = _evaluate_source_scores(
                    scores, bin_ids, positions, arrays, SEED + 100 * spec_index + source_index
                )
                for row in evaluated:
                    row.update(
                        {
                            **identity,
                            "dataset": "SDRDSP",
                            "target_source": "official target_bin_ranges",
                            "source_mat": Path(str(manifests[sea_state]["mat_path"])).name,
                            "source_mat_sha256": manifests[sea_state]["source_signature"]["mat_sha256"],
                            "sea_state": sea_state,
                            "score_epsilon": epsilon,
                            "detection_stride": DETECTION_STRIDE,
                        }
                    )
                source_metric_rows.extend(evaluated)
                observations = np.asarray(arrays["raw"])[positions, bin_ids.astype(np.int64)]
                predictions = observations / np.exp(np.asarray(scores, dtype=np.float64))
                _scr_add(observations, predictions, _evaluation_target_mask(arrays, bin_ids, positions), totals)
        finally:
            del model
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
        per_source_rows.extend(source_metric_rows)
        model_rows = _aggregate_source_rows(source_metric_rows, identity, SEED + spec_index)
        checkpoint_hash = sha256_file(checkpoint)
        for row in model_rows:
            row.update(
                {
                    "estimated_output_scr_db": _scr_value(totals),
                    "scr_sample_count": totals[2],
                    "checkpoint": str(checkpoint.resolve()),
                    "checkpoint_sha256": checkpoint_hash,
                    "best_epoch": state_info.get("best_epoch"),
                    "detection_stride": DETECTION_STRIDE,
                }
            )
        rows.extend(model_rows)
        print(f"[baseline] {spec_index + 1}/{len(specs)} {identity['condition']} {args.model}", flush=True)

    exemplar_banks: dict[str, dict[str, object]] = {}
    seapal_runs = (
        {} if cli.skip_seapal else {
            condition: run_name
            for condition, run_name in SEAPAL_RUNS[group_name].items()
            if condition in selected_conditions
        }
    )
    for condition, run_name in seapal_runs.items():
        matching_specs = [spec for spec in specs if experiment_condition(spec) == condition]
        if not matching_specs:
            raise RuntimeError(f"No baseline condition matches SeaPAL-Gated run {condition}")
        reference_args = parse_main_args(
            source_runner.run_cli_args(task_module.COMMON_ARGS, source_runner.DEEP_TRAIN_ARGS, matching_specs[0])
        )
        states = _target_states(task_name, matching_specs[0], reference_args)
        model, configuration, checkpoint, checkpoint_path = _load_seapal(run_name, device, seapal_dtype)
        exemplar_bank = _install_target_exemplar_bank(
            model,
            configuration,
            arrays_by_state,
            metadata_by_state,
            states,
            device,
        )
        exemplar_banks[condition] = exemplar_bank
        identity = {
            "condition": condition,
            "model": "SeaPAL-Gated†",
            "model_comment": "retrieval-conditioned prototype-aligned language reprogramming; target-domain calibration exemplar bank",
            "run_index": 0,
            "detector": "H1 forecast residual",
            "retrieval_bank_source": exemplar_bank["source"],
            "retrieval_bank_size": exemplar_bank["size"],
            "inference_dtype": cli.seapal_dtype,
        }
        source_metric_rows, totals = [], [0.0, 0.0, 0]
        try:
            for source_index, sea_state in enumerate(states):
                arrays = arrays_by_state[sea_state]
                scores, bin_ids, positions, predictions, observations, epsilon = _seapal_scores(
                    model,
                    configuration,
                    arrays,
                    metadata_by_state[sea_state],
                    cli.seapal_batch_size,
                    device,
                )
                evaluated = _evaluate_source_scores(
                    scores, bin_ids, positions, arrays, SEED + 10000 + 100 * source_index
                )
                for row in evaluated:
                    row.update(
                        {
                            **identity,
                            "dataset": "SDRDSP",
                            "target_source": "official target_bin_ranges",
                            "source_mat": Path(str(manifests[sea_state]["mat_path"])).name,
                            "source_mat_sha256": manifests[sea_state]["source_signature"]["mat_sha256"],
                            "sea_state": sea_state,
                            "score_epsilon": epsilon,
                            "detection_stride": DETECTION_STRIDE,
                        }
                    )
                source_metric_rows.extend(evaluated)
                _scr_add(observations, predictions, _evaluation_target_mask(arrays, bin_ids, positions), totals)
        finally:
            del model
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
        per_source_rows.extend(source_metric_rows)
        sea_rows = _aggregate_source_rows(source_metric_rows, identity, SEED + 10000)
        checkpoint_hash = sha256_file(checkpoint_path)
        for row in sea_rows:
            row.update(
                {
                    "estimated_output_scr_db": _scr_value(totals),
                    "scr_sample_count": totals[2],
                    "checkpoint": str(checkpoint_path.resolve()),
                    "checkpoint_sha256": checkpoint_hash,
                    "best_epoch": int(checkpoint["epoch"]) + 1,
                    "detection_stride": DETECTION_STRIDE,
                }
            )
        rows.extend(sea_rows)
        print(f"[SeaPAL-Gated] {condition}", flush=True)

    os_conditions = (
        ()
        if cli.skip_os_cfar or cli.seapal_only
        else tuple(condition for condition in SEAPAL_RUNS[group_name] if condition in selected_conditions)
    )
    for condition in os_conditions:
        matching = [spec for spec in specs if experiment_condition(spec) == condition]
        reference_args = parse_main_args(
            source_runner.run_cli_args(task_module.COMMON_ARGS, source_runner.DEEP_TRAIN_ARGS, matching[0])
        )
        states = _target_states(task_name, matching[0], reference_args)
        identity = {
            "condition": condition,
            "model": "OS-CFAR",
            "model_comment": "fixed legacy Task-5 ordered-statistic CFAR (guard=14, refs=24, q=0.625)",
            "run_index": 0,
            "detector": "OS-CFAR",
        }
        source_metric_rows, totals = [], [0.0, 0.0, 0]
        for source_index, sea_state in enumerate(states):
            arrays = arrays_by_state[sea_state]
            pulse_count, bin_count = np.asarray(arrays["raw"]).shape
            bin_ids, positions = _reference_coordinates(pulse_count, bin_count)
            scores = np.asarray(arrays["os_scores"])[positions, bin_ids.astype(np.int64)]
            evaluated = _evaluate_source_scores(
                scores, bin_ids, positions, arrays, SEED + 20000 + 100 * source_index
            )
            for row in evaluated:
                row.update(
                    {
                        **identity,
                        "dataset": "SDRDSP",
                        "target_source": "official target_bin_ranges",
                        "source_mat": Path(str(manifests[sea_state]["mat_path"])).name,
                        "source_mat_sha256": manifests[sea_state]["source_signature"]["mat_sha256"],
                        "sea_state": sea_state,
                        "detection_stride": DETECTION_STRIDE,
                    }
                )
            source_metric_rows.extend(evaluated)
            observations = np.asarray(arrays["raw"])[positions, bin_ids.astype(np.int64)]
            predictions = observations / np.sqrt(np.power(10.0, np.asarray(scores, dtype=np.float64) / 10.0))
            _scr_add(observations, predictions, _evaluation_target_mask(arrays, bin_ids, positions), totals)
        per_source_rows.extend(source_metric_rows)
        os_rows = _aggregate_source_rows(source_metric_rows, identity, SEED + 20000)
        for row in os_rows:
            row.update(
                {
                    "estimated_output_scr_db": _scr_value(totals),
                    "scr_sample_count": totals[2],
                    "os_guard_cells": os_config.guard_cells,
                    "os_reference_cells_each_side": os_config.reference_cells_each_side,
                    "os_order_quantile": os_config.order_quantile,
                    "detection_stride": DETECTION_STRIDE,
                }
            )
        rows.extend(os_rows)

    output_dir = cli.output_root / group_name
    output_dir.mkdir(parents=True, exist_ok=True)
    merge_existing = bool(cli.seapal_only or cli.merge_existing)
    existing_protocol: dict[str, object] = {}
    if merge_existing:
        existing_rows = _read_json(output_dir / "all_model_detection_metrics.json")
        existing_per_source_rows = _read_json(output_dir / "per_source_detection_metrics.json")
        existing_protocol = _read_json(output_dir / "detection_protocol.json")
        replaced_pairs = {(str(row.get("model")), str(row.get("condition"))) for row in rows}
        rows = [
            row
            for row in existing_rows
            if (str(row.get("model")), str(row.get("condition"))) not in replaced_pairs
        ] + rows
        per_source_rows = [
            row
            for row in existing_per_source_rows
            if (str(row.get("model")), str(row.get("condition"))) not in replaced_pairs
        ] + per_source_rows
        prior_banks = existing_protocol.get("target_exemplar_banks", {})
        if isinstance(prior_banks, dict):
            exemplar_banks = {**prior_banks, **exemplar_banks}
    if cli.finalize:
        _validate_complete_method_table(rows, group_name)
    _rank_rows(rows)
    write_json(output_dir / "all_model_detection_metrics.json", rows)
    write_csv(output_dir / "all_model_detection_metrics.csv", rows)
    write_json(output_dir / "per_source_detection_metrics.json", per_source_rows)
    write_csv(output_dir / "per_source_detection_metrics.csv", per_source_rows)
    write_json(
        output_dir / "detection_protocol.json",
        {
            "protocol_version": PROTOCOL_VERSION,
            "dataset": "SDRDSP",
            "target_source": "official target_bin_ranges",
            "source_task": str(source_path.resolve()),
            "models": [*MODEL_ORDER, "SeaPAL-Gated†", "OS-CFAR"],
            "calibration_fraction": CALIBRATION_FRACTION,
            "evaluation_fraction": 1.0 - CALIBRATION_FRACTION,
            "detection_stride": DETECTION_STRIDE,
            "pfa_values": list(PFA_VALUES),
            "coordinate_reference_prediction_length": REFERENCE_PRED_LEN,
            "forecast_horizon_used": 1,
            "forecast_lengths": {"baseline_models": 512, "SeaPAL-Gated†": 64},
            "target_exemplar_banks": exemplar_banks,
            "recalculation_scope": (
                "all methods" if cli.finalize or not merge_existing else "partial method merge"
            ),
            "seapal_inference_dtype": cli.seapal_dtype,
            "source_aggregation": "old Task-5 per-source calibration followed by aggregate_file_metrics",
            "bootstrap": {
                "repetitions": BOOTSTRAP_REPETITIONS,
                "block_length": BOOTSTRAP_BLOCK_LENGTH,
                "seed": SEED,
            },
            "target_history": (
                "groupwise complex interpolation between exterior cells defined by the "
                "fixed legacy Task-5 14-cell guard geometry"
            ),
            "h0": "task2_task4_range_bins in the same SDRDSP files",
            "os_cfar": os_config.__dict__,
            "os_cfar_selection": "fixed legacy Task-5 geometry; no target-domain re-optimization",
        },
    )
    write_json(
        cli.output_root / "os_cfar_calibration.json",
        {
            "dataset": "SDRDSP",
            "selection_scope": "fixed legacy Task-5 geometry; no SDRDSP target-label optimization",
            "objective": None,
            "selected": os_config.__dict__,
        },
    )
    print(f"[done] {output_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(run_task("run_radar_journal_task2_cross_sea_state.py"))

"""Append audited SeaPAL H1 detection results to the retained comparison tables.

The script creates no result directory or score dump. It evaluates the final
Task-1 and Task-5 direct-query checkpoints on the exact retained LSTM/S2IPLLM
H1 coordinates, then atomically replaces only SeaPAL rows in the existing
CSV/JSON tables and rebuilds the existing Excel workbook.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path

import numpy as np


DETECT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = DETECT_DIR.parent
for entry in (str(PROJECT_ROOT), str(DETECT_DIR)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

from _compute_estimated_output_scr import _scr_metrics  # noqa: E402
from create_table6_detection_scr_excel import OUTPUT_PATH, build_workbook  # noqa: E402
from detection_protocol import (  # noqa: E402
    add_identity,
    aggregate_file_metrics,
    sha256_file,
    write_csv,
    write_json,
)
from method.V21.audit_result_compatibility import (  # noqa: E402
    audit_legacy_gated_run,
    audit_run,
)
from method.V21.config import ModelConfig  # noqa: E402
from method.V21.model import SeaClutterV21  # noqa: E402
from radar_journal_lstm_os_runner import _evaluate_scores, load_radar_cache  # noqa: E402


OUTPUT_ROOT = (
    PROJECT_ROOT
    / "method"
    / "V21"
    / "outputs"
    / "formal_direct_matched_t64_p64_bs62_seed2026"
)
RESULT_ROOT = DETECT_DIR / "lstm_os_results"
CACHE_DIR = DETECT_DIR / "cache" / "radar_journal_target"
CACHE_MANIFEST = (
    CACHE_DIR
    / "radar_journal_2022_20221112210100_HH_T1_seaclutter.meta_radar_target.json"
)
CALIBRATION_FRACTION = 0.20
METHOD_NAME = "SeaPAL"
DETECTOR_NAME = "SeaPAL forecast-residual"
LEGACY_GATED = False
SEED = 2026
REFERENCE_PRED_LEN = 512
RUNS = (
    {
        "task": "radar_journal_2022_cross_range_bin",
        "condition": "default",
        "run_name": "task1_v21_t64_p64_bs62_seed2026",
    },
    {
        "task": "radar_journal_task5_original_time_split",
        "condition": "default",
        "run_name": "task5_v21_t64_p64_bs62_seed2026",
    },
)


def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _replace_method_rows(
    rows: list[dict[str, object]], new_rows: list[dict[str, object]]
) -> list[dict[str, object]]:
    return [row for row in rows if str(row.get("forecast_model")) != METHOD_NAME] + new_rows


def _metadata_by_bin(bins: np.ndarray, source_metadata: dict[str, object]) -> np.ndarray:
    values = np.zeros((bins.size, 14), dtype=np.float32)
    values[:, 0] = bins.astype(np.float32) * float(source_metadata["range_resolution_m"]) / 5000.0
    values[:, 1] = float(source_metadata["sea_state"]) / 5.0
    values[:, 2] = float(source_metadata["wind_speed_mps"]) / 30.0
    values[:, 3] = float(source_metadata["effective_wave_height_m"]) / 5.0
    values[:, 4] = 1.0
    values[:, 12] = 1.0
    values[:, 13] = 1.0
    return values


def _clean_complex_history(
    cache_manifest: dict[str, object], arrays: dict[str, np.ndarray]
) -> np.ndarray:
    import h5py

    metadata = _read_json(Path(str(cache_manifest["metadata_path"])))
    mat_path = Path(str(cache_manifest["mat_path"]))
    h0_bins = np.asarray(arrays["h0_bins"], dtype=np.int64)
    target_bins = np.asarray(arrays["target_bins"], dtype=np.int64)
    left_bin, right_bin = [int(value) for value in cache_manifest["guard_reference_bins"]]
    required = np.unique(np.concatenate((h0_bins, [left_bin, right_bin]))).astype(np.int64)
    with h5py.File(mat_path, "r") as handle:
        dataset = handle[str(metadata.get("variable", "amplitude_complex_T1"))]
        raw = dataset[required, :]
    if raw.dtype.fields is None or not {"real", "imag"}.issubset(raw.dtype.fields):
        raise TypeError(f"Unexpected HDF5 complex layout: {raw.dtype}")
    selected = raw["real"].astype(np.float32) + 1j * raw["imag"].astype(np.float32)
    by_bin = {int(bin_value): selected[index] for index, bin_value in enumerate(required)}
    output = np.empty((selected.shape[1], len(arrays["bins"])), dtype=np.complex64)
    for index, bin_value in enumerate(h0_bins):
        output[:, index] = by_bin[int(bin_value)]
    left = by_bin[left_bin]
    right = by_bin[right_bin]
    for offset, target_bin in enumerate(target_bins):
        ratio = (int(target_bin) - left_bin) / float(right_bin - left_bin)
        output[:, len(h0_bins) + offset] = (1.0 - ratio) * left + ratio * right
    amplitude_delta = float(np.max(np.abs(np.abs(output) - np.asarray(arrays["clean"])) ))
    if amplitude_delta > 0.03:
        raise RuntimeError(f"Complex-history/cache amplitude alignment failed: {amplitude_delta}")
    return output


def _model_config(configuration: dict[str, object]) -> ModelConfig:
    values = dict(configuration["config"]["ModelConfig"])
    values["texture_scales"] = tuple(values["texture_scales"])
    values["complex_lags"] = tuple(values["complex_lags"])
    values["llm_path"] = str(PROJECT_ROOT / "hf" / "gpt2")
    result = ModelConfig(**values)
    result.validate()
    return result


def _load_model(run_dir: Path, device):
    import torch

    configuration = _read_json(run_dir / "configuration.json")
    checkpoint_path = run_dir / "checkpoints" / "best_mse.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = SeaClutterV21(_model_config(configuration), legacy_query_gating=LEGACY_GATED)
    model.load_state_dict(checkpoint["model"], strict=True)
    model.to(device).eval()
    return model, checkpoint, configuration, checkpoint_path


def _infer(
    model,
    configuration: dict[str, object],
    clean_complex: np.ndarray,
    arrays: dict[str, np.ndarray],
    cache_manifest: dict[str, object],
    device,
    batch_size: int,
):
    import torch

    seq_len = int(configuration["config"]["DataConfig"]["context_len"])
    pred_len = int(configuration["config"]["DataConfig"]["pred_len"])
    if (seq_len, pred_len) != (64, 64):
        raise RuntimeError(f"SeaPAL detection requires 64->64, found {seq_len}->{pred_len}")
    pulse_count, bin_count = clean_complex.shape
    starts = np.arange(
        0,
        pulse_count - seq_len - REFERENCE_PRED_LEN + 1,
        int(configuration["config"]["DataConfig"]["predict_stride"]),
        dtype=np.int64,
    )
    bin_ids = np.repeat(np.arange(bin_count, dtype=np.int16), starts.size)
    start_ids = np.tile(starts, bin_count)
    target_positions = start_ids + seq_len
    x_offsets = np.arange(seq_len, dtype=np.int64)
    affines = np.asarray(
        configuration["data"]["train"]["physical_feature_affines"], dtype=np.float32
    )
    if affines.shape != (3, 2) or np.any(affines[:, 0] <= 0.0):
        raise RuntimeError(f"Invalid SeaPAL physical feature affines: {affines}")
    source_metadata = _read_json(Path(str(cache_manifest["metadata_path"])))
    metadata = _metadata_by_bin(np.asarray(arrays["bins"]), source_metadata)
    observations = np.asarray(arrays["raw"])[target_positions, bin_ids.astype(np.int64)]
    predictions = np.empty(start_ids.size, dtype=np.float32)
    epsilon = max(float(np.median(np.asarray(arrays["clean"]))) * 1e-6, 1e-12)

    with torch.inference_mode():
        for lower in range(0, start_ids.size, batch_size):
            upper = min(lower + batch_size, start_ids.size)
            batch_starts = start_ids[lower:upper]
            batch_bins = bin_ids[lower:upper].astype(np.int64, copy=False)
            indices = batch_starts[:, None] + x_offsets[None, :]
            complex_values = clean_complex[indices, batch_bins[:, None]]
            physical = np.stack(
                (complex_values.real, complex_values.imag, np.abs(complex_values)), axis=-1
            ).astype(np.float32, copy=False)
            normalized = physical * affines[None, None, :, 0] + affines[None, None, :, 1]
            batch_x = torch.from_numpy(normalized).to(device=device, dtype=torch.float32)
            batch_meta = torch.from_numpy(metadata[batch_bins]).to(device=device, dtype=torch.float32)
            batch_affines = torch.from_numpy(
                np.broadcast_to(affines, (upper - lower, 3, 2)).copy()
            ).to(device=device, dtype=torch.float32)
            output = model(batch_x, batch_meta, batch_affines)
            values = output["raw_prediction"][:, 0].detach().float().cpu().numpy()
            if not np.all(np.isfinite(values)):
                raise FloatingPointError("SeaPAL produced non-finite H1 predictions")
            predictions[lower:upper] = values
    scores = np.log(np.maximum(observations, epsilon)) - np.log(
        np.maximum(predictions, epsilon)
    )
    return predictions, observations, scores.astype(np.float32), bin_ids, target_positions, epsilon, affines


def _evaluate_one(spec, arrays, cache_manifest, clean_complex, device, batch_size):
    run_dir = OUTPUT_ROOT / spec["run_name"]
    model, checkpoint, configuration, checkpoint_path = _load_model(run_dir, device)
    try:
        prediction, observation, scores, bin_ids, target_positions, epsilon, affines = _infer(
            model, configuration, clean_complex, arrays, cache_manifest, device, batch_size
        )
    finally:
        del model
        gc.collect()
        if device.type == "cuda":
            import torch

            torch.cuda.empty_cache()

    base_rows = _evaluate_scores(
        scores, bin_ids, target_positions, arrays, CALIBRATION_FRACTION, SEED
    )
    identity = {
        "task": spec["task"],
        "condition": spec["condition"],
        "forecast_model": METHOD_NAME,
        "detector": DETECTOR_NAME,
    }
    common = {
        "source_mat": Path(str(cache_manifest["mat_path"])).name,
        "sea_state": cache_manifest.get("sea_state"),
        "source_mat_sha256": cache_manifest["source_signature"]["mat_sha256"],
        "checkpoint": str(checkpoint_path.resolve()),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "best_epoch": int(checkpoint["epoch"]) + 1,
        "calibration_fraction": CALIBRATION_FRACTION,
        "score_epsilon": epsilon,
        "forecast_protocol": (
            f"{METHOD_NAME} 64->64; H1 evaluated on retained 64->512 baseline coordinates"
        ),
    }
    detection_rows = []
    for row in add_identity(base_rows, identity):
        row.update(common)
        detection_rows.append(row)
    aggregate_rows = add_identity(aggregate_file_metrics(base_rows, 1000, SEED), identity)

    reference_rows = _read_json(RESULT_ROOT / spec["task"] / "aggregate_metrics.json")
    reference = [row for row in reference_rows if str(row.get("forecast_model")) == "LSTM"]
    expected_counts = {(int(row["h0_count"]), int(row["h1_count"])) for row in reference}
    actual_counts = {(int(row["h0_count"]), int(row["h1_count"])) for row in aggregate_rows}
    if len(expected_counts) != 1 or actual_counts != expected_counts:
        raise RuntimeError(
            f"SeaPAL detection coordinates differ from LSTM: expected={expected_counts}, actual={actual_counts}"
        )

    h0_count = int(np.asarray(arrays["h0_bins"]).size)
    evaluation_cut = int(np.asarray(arrays["raw"]).shape[0] * CALIBRATION_FRACTION)
    h1 = (target_positions >= evaluation_cut) & (bin_ids >= h0_count)
    cut_power = np.square(np.maximum(observation[h1].astype(np.float64), epsilon))
    clutter_power = np.square(np.maximum(prediction[h1].astype(np.float64), epsilon))
    scr_row = {
        **identity,
        "checkpoint": str(checkpoint_path.resolve()),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "source_mat_sha256": cache_manifest["source_signature"]["mat_sha256"],
        "target_bins_0based": [int(value) for value in arrays["target_bins"].tolist()],
        "evaluation_time_start": int(np.min(target_positions[h1])),
        "evaluation_time_end": int(np.max(target_positions[h1])),
        "calibration_fraction_excluded": CALIBRATION_FRACTION,
        "clutter_estimator": f"{METHOD_NAME} validation-selected H1 conditional-mean amplitude squared",
        **_scr_metrics(cut_power, clutter_power, target_positions[h1], 20_310_001),
        "score_epsilon": epsilon,
        "forecast_best_epoch": int(checkpoint["epoch"]) + 1,
        "forecast_prediction_floor_fraction": float(np.mean(prediction[h1] <= epsilon)),
    }
    audit = {
        "model": METHOD_NAME,
        "run_name": spec["run_name"],
        "checkpoint": str(checkpoint_path.resolve()),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "best_epoch": int(checkpoint["epoch"]) + 1,
        "selection_uses_detection_data": False,
        "architecture": (
            "softmax-gated weighted sum of four 160-dimensional query states followed by Linear(160,6)"
            if LEGACY_GATED
            else "Concat(4x160)->Linear(640,6); no query gate or aggregation"
        ),
        "forecast_args": {
            "seq_len": 64,
            "pred_len": 64,
            "detection_horizon": 1,
            "coordinate_reference_pred_len": REFERENCE_PRED_LEN,
            "predict_stride": int(configuration["config"]["DataConfig"]["predict_stride"]),
            "physical_feature_affines": affines.tolist(),
            "batch_size_runtime_only": batch_size,
        },
    }
    return detection_rows, aggregate_rows, scr_row, audit


def _update_existing(spec, detection_rows, aggregate_rows, scr_row, audit):
    result_dir = RESULT_ROOT / spec["task"]
    per_path = result_dir / "per_source_metrics.json"
    aggregate_path = result_dir / "aggregate_metrics.json"
    scr_path = result_dir / "estimated_output_scr_metrics.json"
    manifest_path = result_dir / "experiment_manifest.json"
    per_rows = _replace_method_rows(_read_json(per_path), detection_rows)
    aggregate = _replace_method_rows(_read_json(aggregate_path), aggregate_rows)
    scr_payload = _read_json(scr_path)
    scr_payload["rows"] = _replace_method_rows(list(scr_payload["rows"]), [scr_row])
    scr_payload["protocol"]["methods"][METHOD_NAME] = (
        f"P_C_hat=max({METHOD_NAME} validation-selected H1 conditional-mean amplitude, "
        "score_epsilon)^2."
    )
    manifest = _read_json(manifest_path)
    if DETECTOR_NAME not in manifest["methods"]:
        manifest["methods"].append(DETECTOR_NAME)
    if METHOD_NAME not in manifest["forecast_models"]:
        manifest["forecast_models"].append(METHOD_NAME)
    additional = [
        item for item in manifest.get("additional_runs", []) if str(item.get("model")) != METHOD_NAME
    ]
    additional.append(audit)
    manifest["additional_runs"] = additional
    comparison_key = (
        "seapal_gated_legacy_controlled_comparison"
        if LEGACY_GATED
        else "seapal_controlled_comparison"
    )
    manifest[comparison_key] = {
        "manuscript_role": "legacy comparison/ablation" if LEGACY_GATED else "final method",
        "detector": DETECTOR_NAME,
        "horizon_index": 0,
        "history_length": 64,
        "native_prediction_length": 64,
        "coordinate_reference_prediction_length": REFERENCE_PRED_LEN,
        "calibration_fraction": CALIBRATION_FRACTION,
        "h0_h1_and_time_coordinates": "identical to retained LSTM and S2IPLLM",
        "thresholding": "same conformal empirical-CFAR calibration",
    }
    write_json(per_path, per_rows)
    write_csv(result_dir / "per_source_metrics.csv", per_rows)
    write_json(aggregate_path, aggregate)
    write_csv(result_dir / "aggregate_metrics.csv", aggregate)
    write_json(scr_path, scr_payload)
    write_csv(result_dir / "estimated_output_scr_metrics.csv", list(scr_payload["rows"]))
    write_json(manifest_path, manifest)


def main(argv: list[str] | None = None) -> int:
    import torch

    global OUTPUT_ROOT, METHOD_NAME, DETECTOR_NAME, LEGACY_GATED
    parser = argparse.ArgumentParser(description="Append final SeaPAL detection rows in place")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=62)
    parser.add_argument("--variant", choices=("final", "legacy-gated"), default="final")
    args = parser.parse_args(argv)
    LEGACY_GATED = args.variant == "legacy-gated"
    if LEGACY_GATED:
        OUTPUT_ROOT = (
            PROJECT_ROOT / "method" / "V21" / "outputs" / "formal_t64_p64_bs62_seed2026"
        )
        METHOD_NAME = "SeaPAL-Gated"
        DETECTOR_NAME = "SeaPAL-Gated forecast-residual"
    if args.batch_size < 1:
        raise ValueError("--batch-size must be positive")
    failures = []
    for spec in RUNS:
        run_dir = OUTPUT_ROOT / spec["run_name"]
        if not run_dir.is_dir():
            failures.append(f"{spec['run_name']}: missing run directory")
            continue
        auditor = audit_legacy_gated_run if LEGACY_GATED else audit_run
        failures.extend(f"{spec['run_name']}: {issue}" for issue in auditor(run_dir))
    required = [CACHE_MANIFEST, *[RESULT_ROOT / spec["task"] / "experiment_manifest.json" for spec in RUNS]]
    failures.extend(f"missing required artifact: {path}" for path in required if not path.exists())
    if failures:
        raise RuntimeError("SeaPAL detection aborted before modifying retained results:\n" + "\n".join(failures))

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA device is unavailable: {device}")
    cache_manifest = _read_json(CACHE_MANIFEST)
    arrays = load_radar_cache(CACHE_DIR, cache_manifest)
    clean_complex = _clean_complex_history(cache_manifest, arrays)
    computed = [
        (spec, _evaluate_one(spec, arrays, cache_manifest, clean_complex, device, args.batch_size))
        for spec in RUNS
    ]
    for spec, result in computed:
        _update_existing(spec, *result)
    build_workbook(OUTPUT_PATH)
    print(f"[done] appended SeaPAL to {len(computed)} retained detection conditions", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

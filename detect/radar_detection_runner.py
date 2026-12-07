"""Run the same forecast-innovation detector for every model in a source task."""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
import os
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
    load_cache_file,
    parse_float_list,
    parse_int_list,
    prepare_ipix_cache,
    sha256_file,
    write_csv,
    write_json,
)
from utils.config_args import parse_main_args, set_seed  # noqa: E402


PROTOCOL_VERSION = "forecast_innovation_ecfar_ipix_v1"
DEFAULT_HORIZONS = "0,31,63,127,255,511"
DEFAULT_PFA = "0.01,0.001,0.0001"


def _load_module(path: Path, module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load Python module from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_source_task(source_script_name: str):
    source_path = SOURCE_SCRIPT_DIR / source_script_name
    if not source_path.exists():
        raise FileNotFoundError(source_path)
    module_name = "_detection_source_" + source_path.stem
    return source_path, _load_module(source_path, module_name)


def source_runs(task_module) -> list[dict[str, object]]:
    build_runs = task_module.__dict__.get("build_runs")
    if callable(build_runs):
        return list(build_runs())
    all_runs = task_module.__dict__.get("all_runs")
    if callable(all_runs):
        return list(all_runs())
    raise AttributeError("Source task exposes neither build_runs() nor all_runs().")


def experiment_condition(spec: dict[str, object]) -> str:
    if "train_sea_state" in spec:
        targets = "".join(str(value) for value in spec.get("test_sea_states", []))
        return f"train_ss{spec['train_sea_state']}_test_ss{targets}"
    name = str(spec.get("name", ""))
    if name.startswith("ss") and "_" in name:
        return name.rsplit("_", 1)[0]
    return "default"


def _protocol_payload(cli, source_path: Path, cache_manifest: dict[str, object]) -> dict[str, object]:
    return {
        "protocol_version": PROTOCOL_VERSION,
        "source_task_script": str(source_path.resolve()),
        "source_task_sha256": sha256_file(source_path),
        "ipix_cache_manifest": cache_manifest,
        "horizons": list(cli.horizons),
        "pfa_values": list(cli.pfa_values),
        "calibration_fraction": cli.calibration_fraction,
        "detection_stride": cli.detection_stride,
        "score": "log(max(amplitude_raw, epsilon)) - log(max(predicted_clean_amplitude, epsilon))",
        "threshold": "finite-sample conservative empirical upper-tail conformal order statistic",
        "calibration": "first chronological fraction of official pure-clutter bins only",
        "evaluation_h0": "remaining chronological fraction of bins outside all official affected bins",
        "evaluation_h1": "remaining chronological fraction of official primary target bins",
        "point_target_mask_role": "audit metadata only; never used for thresholding or the primary label",
        "bootstrap": {
            "method": "circular moving-block bootstrap over prediction-time rates",
            "repetitions": cli.bootstrap_repetitions,
            "block_length_prediction_points": cli.block_length,
            "seed": cli.seed,
        },
        "execution_controls": {
            "requested_device": cli.device,
            "batch_size_override": cli.batch_size,
            "require_completed_source_run": not cli.allow_incomplete,
            "verify_source_cache_hashes": not cli.skip_cache_hash_verification,
            "save_score_arrays": cli.save_scores,
        },
    }


def _fingerprint(payload: object) -> str:
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _select_device(text: str):
    import torch

    requested = str(text).strip().lower()
    if requested == "auto":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required by default for the full model suite; pass --device cpu explicitly to override.")
        return torch.device("cuda:0")
    device = torch.device(text)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"Requested {device}, but CUDA is unavailable.")
    return device


def _load_model(forecast_args, checkpoint_path: Path, device):
    import torch
    from run_main import build_model
    from utils.tools import load_content

    set_seed(int(forecast_args.seed))
    forecast_args.content = load_content(forecast_args)
    model = build_model(forecast_args)
    try:
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    except TypeError:
        state = torch.load(checkpoint_path, map_location="cpu")
    if not isinstance(state, dict):
        raise TypeError(f"Checkpoint is not a state_dict: {checkpoint_path}")
    incompatible = model.load_state_dict(state, strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(
            f"Strict checkpoint load reported missing={incompatible.missing_keys}, "
            f"unexpected={incompatible.unexpected_keys}"
        )
    model.to(device)
    model.eval()
    return model


def _time_marks(sweeps: np.ndarray) -> np.ndarray:
    length = int(sweeps.size)
    position = np.arange(length, dtype=np.float64) / float(max(length - 1, 1))
    raw = sweeps.astype(np.float64, copy=False)
    denominator = max(float(np.max(raw) - np.min(raw)), 1.0)
    step_normalized = (raw - float(np.min(raw))) / denominator
    phase = 2.0 * np.pi * position
    return np.stack([position, np.sin(phase), np.cos(phase), step_normalized], axis=1).astype(np.float32)


def _lstm_h1(model, batch_x):
    """Compute the exact first LSTM decoder step without materializing H2-H512."""
    import torch

    encoder_outputs, encoder_state = model.encoder(batch_x)
    decoder_state = model._decoder_initial_state(encoder_state)
    last_target = model._last_known_target(batch_x, None)
    horizon = model.horizon_embedding(torch.zeros(1, device=batch_x.device, dtype=torch.long))
    decoder_input = model.decoder_norm(model.value_projection(last_target) + horizon.unsqueeze(0))
    decoder_output, _ = model.decoder(decoder_input, decoder_state)
    context = model.attention(encoder_outputs, decoder_output)
    delta = model.output_head(torch.cat([decoder_output, context], dim=-1))
    return last_target + delta if model.use_residual else delta


def infer_cache_file(
    model,
    forecast_args,
    arrays: dict[str, np.ndarray],
    scaler: dict[str, object],
    horizons: tuple[int, ...],
    batch_size: int,
    device,
    detection_stride: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    import torch
    from utils.tools import recursive_forecast

    clean = np.asarray(arrays["clean"], dtype=np.float32)
    raw = np.asarray(arrays["raw"], dtype=np.float32)
    sweeps = np.asarray(arrays["sweeps"], dtype=np.int64)
    bins = np.asarray(arrays["bins"], dtype=np.int16)
    offsets = np.asarray(arrays["offsets"], dtype=np.int64)
    lengths = np.diff(offsets)
    num_bins = int(bins.size)
    seq_len = int(forecast_args.seq_len)
    label_len = int(forecast_args.label_len)
    pred_len = int(forecast_args.pred_len)
    if max(horizons) >= pred_len:
        raise ValueError(f"Requested horizon {max(horizons)} is outside pred_len={pred_len}.")
    starts_by_bin = []
    bin_id_parts = []
    for bin_index, length in enumerate(lengths):
        last_start = int(length) - seq_len - pred_len
        if last_start < 0:
            raise ValueError(
                f"IPIX range-bin sequence is shorter than seq_len + pred_len: "
                f"bin={bins[bin_index]}, length={length}, required={seq_len + pred_len}"
            )
        stride = int(detection_stride or forecast_args.predict_stride)
        bin_starts = np.arange(0, last_start + 1, stride, dtype=np.int64)
        starts_by_bin.append(bin_starts)
        bin_id_parts.append(np.full(bin_starts.size, bin_index, dtype=np.int16))
    start_ids = np.concatenate(starts_by_bin)
    bin_ids = np.concatenate(bin_id_parts)
    target_positions = start_ids[None, :] + seq_len + np.asarray(horizons, dtype=np.int64)[:, None]
    target_global_indices = offsets[bin_ids.astype(np.int64)][None, :] + target_positions
    target_times = sweeps[target_global_indices]
    scores = np.empty((len(horizons), start_ids.size), dtype=np.float32)

    data_min = float(scaler["data_min"])
    data_range = float(scaler["data_range"])
    normalized = (clean - data_min) / data_range
    marks = np.empty((sweeps.size, 4), dtype=np.float32)
    for bin_index in range(num_bins):
        lower, upper = int(offsets[bin_index]), int(offsets[bin_index + 1])
        marks[lower:upper] = _time_marks(sweeps[lower:upper])
    epsilon = max(float(np.median(clean)) * 1e-6, 1e-12)
    x_offsets = np.arange(seq_len, dtype=np.int64)
    y_offsets = np.arange(label_len + pred_len, dtype=np.int64)

    with torch.inference_mode():
        for lower in range(0, start_ids.size, batch_size):
            upper = min(lower + batch_size, start_ids.size)
            batch_starts = start_ids[lower:upper]
            batch_bins = bin_ids[lower:upper].astype(np.int64, copy=False)
            batch_offsets = offsets[batch_bins]
            x_indices = batch_offsets[:, None] + batch_starts[:, None] + x_offsets[None, :]
            y_indices = batch_offsets[:, None] + batch_starts[:, None] + seq_len - label_len + y_offsets[None, :]
            batch_x_np = normalized[x_indices][:, :, None]
            batch_x_mark_np = marks[x_indices]
            batch_y_mark_np = marks[y_indices]
            batch_x = torch.from_numpy(batch_x_np).to(device=device, dtype=torch.float32)
            batch_x_mark = torch.from_numpy(batch_x_mark_np).to(device=device, dtype=torch.float32)
            batch_y_mark = torch.from_numpy(batch_y_mark_np).to(device=device, dtype=torch.float32)
            if tuple(horizons) == (0,) and model.__class__.__module__ == "models.LSTM":
                outputs = _lstm_h1(model, batch_x)
                selected = outputs[:, 0, :].detach().float().cpu().numpy()[None, :, 0]
            else:
                outputs = recursive_forecast(
                    forecast_args,
                    model,
                    batch_x,
                    batch_x_mark,
                    batch_y_mark,
                    horizon=pred_len,
                )
                if outputs.ndim != 3 or outputs.shape[1] != pred_len or outputs.shape[2] != 1:
                    raise RuntimeError(f"Unexpected model output shape: {tuple(outputs.shape)}")
                selected = outputs[:, list(horizons), 0].detach().float().cpu().numpy().T
            if outputs.ndim != 3 or outputs.shape[2] != 1:
                raise RuntimeError(f"Unexpected model output shape: {tuple(outputs.shape)}")
            if not np.all(np.isfinite(selected)):
                count = int(np.size(selected) - np.count_nonzero(np.isfinite(selected)))
                raise FloatingPointError(f"Model emitted {count} non-finite forecast values.")
            predicted_clean = selected * data_range + data_min
            for horizon_offset in range(len(horizons)):
                observation_indices = (
                    batch_offsets + target_positions[horizon_offset, lower:upper]
                )
                observation = raw[observation_indices]
                scores[horizon_offset, lower:upper] = (
                    np.log(np.maximum(observation, epsilon))
                    - np.log(np.maximum(predicted_clean[horizon_offset], epsilon))
                ).astype(np.float32)
            if device.type == "cuda" and lower % max(batch_size * 100, 1) == 0:
                torch.cuda.empty_cache()
    return scores, bin_ids, target_times, target_positions, epsilon


def _save_scores(
    path: Path,
    scores: np.ndarray,
    bin_ids: np.ndarray,
    target_times: np.ndarray,
    target_positions: np.ndarray,
    horizons: tuple[int, ...],
    epsilon: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(
            handle,
            scores=scores,
            bin_ids=bin_ids,
            target_times=target_times,
            target_positions=target_positions,
            horizons=np.asarray(horizons, dtype=np.int16),
            epsilon=np.asarray([epsilon], dtype=np.float64),
        )
    os.replace(temporary, path)


def _load_scores(path: Path, horizons: tuple[int, ...]):
    with np.load(path, allow_pickle=False) as archive:
        stored_horizons = tuple(int(value) for value in archive["horizons"].tolist())
        if stored_horizons != horizons:
            raise ValueError(f"Score-cache horizons differ: {stored_horizons} vs {horizons}")
        return (
            archive["scores"],
            archive["bin_ids"],
            archive["target_times"],
            archive["target_positions"],
            float(archive["epsilon"][0]),
        )


def _run_output_dir(cli, task_module, result_dir: Path, run_idx: int) -> Path:
    group_name = str(getattr(task_module, "GROUP_NAME", Path(cli.source_script).stem))
    suffix = result_dir.name if int(run_idx) == 0 else f"{result_dir.name}_itr{run_idx}"
    return cli.output_root / group_name / suffix


def run_one_checkpoint(
    cli,
    task_module,
    spec: dict[str, object],
    forecast_args,
    result_dir: Path,
    checkpoint_path: Path,
    run_idx: int,
    cache_manifest: dict[str, object],
    protocol_payload: dict[str, object],
    device,
) -> dict[str, object]:
    output_dir = _run_output_dir(cli, task_module, result_dir, run_idx)
    checkpoint_hash = sha256_file(checkpoint_path)
    identity = {
        "task": str(getattr(task_module, "GROUP_NAME", Path(cli.source_script).stem)),
        "condition": experiment_condition(spec),
        "model": str(forecast_args.model),
        "model_comment": str(forecast_args.model_comment),
        "run_index": int(run_idx),
    }
    run_manifest = {
        **identity,
        "protocol_fingerprint": _fingerprint(protocol_payload),
        "checkpoint": str(checkpoint_path.resolve()),
        "checkpoint_sha256": checkpoint_hash,
        "source_result_dir": str(result_dir.resolve()),
        "forecast_args": jsonable_args(forecast_args),
    }
    run_fingerprint = _fingerprint(run_manifest)
    summary_path = output_dir / "aggregate_metrics.json"
    manifest_path = output_dir / "run_manifest.json"
    if manifest_path.exists() and not cli.force:
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        if previous.get("run_fingerprint") != run_fingerprint:
            raise RuntimeError(f"Existing result fingerprint differs; use --force after auditing: {output_dir}")
        if summary_path.exists():
            print(f"[skip] {identity['condition']} | {identity['model']} | verified completed result", flush=True)
            return json.loads(summary_path.read_text(encoding="utf-8"))

    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(manifest_path, {**run_manifest, "run_fingerprint": run_fingerprint})
    model = _load_model(forecast_args, checkpoint_path, device)
    all_file_rows: list[dict[str, object]] = []
    try:
        for file_index, record in enumerate(cache_manifest["files"]):
            source_name = str(record["source_csv"])
            score_path = output_dir / "scores" / (Path(source_name).stem + "_scores.npz")
            arrays = load_cache_file(cli.cache_dir, record)
            if score_path.exists() and not cli.force:
                scores, bin_ids, target_times, target_positions, epsilon = _load_scores(score_path, cli.horizons)
                print(f"[scores] {file_index + 1}/{len(cache_manifest['files'])} reuse {source_name}", flush=True)
            else:
                print(f"[infer] {file_index + 1}/{len(cache_manifest['files'])} {source_name}", flush=True)
                scores, bin_ids, target_times, target_positions, epsilon = infer_cache_file(
                    model,
                    forecast_args,
                    arrays,
                    cache_manifest["scaler"],
                    cli.horizons,
                    cli.batch_size or int(forecast_args.eval_batch_size),
                    device,
                    cli.detection_stride,
                )
                if cli.save_scores:
                    _save_scores(
                        score_path,
                        scores,
                        bin_ids,
                        target_times,
                        target_positions,
                        cli.horizons,
                        epsilon,
                    )
            lengths = np.diff(np.asarray(arrays["offsets"], dtype=np.int64))
            calibration_limits = np.floor(lengths * cli.calibration_fraction).astype(np.int64)
            calibration_flags = target_positions < calibration_limits[bin_ids.astype(np.int64)][None, :]
            rows = evaluate_file_scores(
                scores=scores,
                horizons=cli.horizons,
                bin_ids=bin_ids,
                target_times=target_times,
                bins=arrays["bins"],
                primary_bins=arrays["primary_bins"],
                affected_bins=arrays["affected_bins"],
                calibration_cut=0,
                pfa_values=cli.pfa_values,
                bootstrap_repetitions=cli.bootstrap_repetitions,
                block_length=cli.block_length,
                seed=cli.seed + file_index * 100_003,
                calibration_flags=calibration_flags,
            )
            for row in rows:
                row.update(
                    {
                        "source_csv": source_name,
                        "source_sha256": record["source_sha256"],
                        "row_count": record["row_count"],
                        "num_sweeps_min": record["num_sweeps_min"],
                        "num_sweeps_max": record["num_sweeps_max"],
                        "primary_bins_0based": json.dumps(record["primary_bins_0based"]),
                        "affected_bins_0based": json.dumps(record["affected_bins_0based"]),
                        "calibration_fraction_per_range_bin": cli.calibration_fraction,
                        "score_epsilon": epsilon,
                    }
                )
            all_file_rows.extend(rows)
    finally:
        del model
        gc.collect()
        if device.type == "cuda":
            import torch

            torch.cuda.empty_cache()

    aggregate = aggregate_file_metrics(all_file_rows, cli.bootstrap_repetitions, cli.seed)
    identified_file_rows = add_identity(all_file_rows, identity)
    identified_aggregate = add_identity(aggregate, identity)
    write_csv(output_dir / "per_file_metrics.csv", identified_file_rows)
    write_json(output_dir / "per_file_metrics.json", identified_file_rows)
    write_csv(output_dir / "aggregate_metrics.csv", identified_aggregate)
    write_json(summary_path, identified_aggregate)
    print(f"[done] {identity['condition']} | {identity['model']} | {output_dir}", flush=True)
    return identified_aggregate


def compile_task_results(output_root: Path, task_name: str, summaries: list[dict[str, object]]) -> None:
    rows = [row for summary in summaries for row in summary]
    ranking_groups: dict[tuple[str, int, float], list[dict[str, object]]] = {}
    for row in rows:
        key = (str(row["condition"]), int(row["horizon_index"]), float(row["requested_pfa"]))
        ranking_groups.setdefault(key, []).append(row)
    for group in ranking_groups.values():
        ordered = sorted(
            group,
            key=lambda row: (-float(row["macro_pd"]), -float(row["macro_roc_auc"]), str(row["model"])),
        )
        for rank, row in enumerate(ordered, start=1):
            row["pd_rank_within_condition"] = rank
    task_dir = output_root / task_name
    write_csv(task_dir / "all_model_detection_metrics.csv", rows)
    write_json(task_dir / "all_model_detection_metrics.json", rows)


def build_cli(source_script_name: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate validation-best forecasting checkpoints with one fixed IPIX target detector."
    )
    parser.set_defaults(source_script=source_script_name)
    parser.add_argument("--device", default="auto", help="Torch device. Full experiments default to CUDA.")
    parser.add_argument("--output-root", type=Path, default=DETECT_DIR / "results")
    parser.add_argument("--cache-dir", type=Path, default=DETECT_DIR / "cache" / "ipix_vv_clean")
    parser.add_argument(
        "--ipix-dir",
        type=Path,
        default=PROJECT_ROOT / "dataset" / "sea_clutter" / "IPIX_Dartmouth" / "csv_vv_ipix_clean",
    )
    parser.add_argument("--horizons", type=parse_int_list, default=parse_int_list(DEFAULT_HORIZONS))
    parser.add_argument("--pfa-values", type=parse_float_list, default=parse_float_list(DEFAULT_PFA))
    parser.add_argument("--calibration-fraction", type=float, default=0.20)
    parser.add_argument(
        "--detection-stride",
        type=int,
        default=256,
        help="Systematic H1 evaluation stride shared by every forecasting model.",
    )
    parser.add_argument("--bootstrap-repetitions", type=int, default=1000)
    parser.add_argument("--block-length", type=int, default=256)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--batch-size", type=int, default=0, help="0 preserves each model's original eval batch size.")
    parser.add_argument("--models", default="", help="Comma-separated architecture filter; empty means every model.")
    parser.add_argument("--conditions", default="", help="Comma-separated condition filter; empty means every condition.")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--rebuild-cache", action="store_true")
    parser.add_argument("--skip-cache-hash-verification", action="store_true")
    parser.add_argument("--allow-incomplete", action="store_true", help="Permit a checkpoint without a completed source run.")
    parser.add_argument("--no-save-scores", dest="save_scores", action="store_false")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.set_defaults(save_scores=True)
    return parser


def _selected(value: str, candidate: str) -> bool:
    selected = {item.strip().lower() for item in str(value).split(",") if item.strip()}
    return not selected or candidate.lower() in selected


def run_task(source_script_name: str, argv: list[str] | None = None) -> int:
    cli = build_cli(source_script_name).parse_args(argv)
    if not (0.0 < cli.calibration_fraction < 1.0):
        raise ValueError("--calibration-fraction must be in (0, 1).")
    if cli.bootstrap_repetitions < 0 or cli.block_length <= 0 or cli.batch_size < 0 or cli.detection_stride < 1:
        raise ValueError("Bootstrap repetitions and batch size must be non-negative; block length must be positive.")
    cli.output_root = cli.output_root.resolve()
    cli.cache_dir = cli.cache_dir.resolve()
    cli.ipix_dir = cli.ipix_dir.resolve()
    source_path, task_module = load_source_task(source_script_name)
    import scripts.radar_experiment_runner as source_runner

    runs = source_runs(task_module)
    cache_manifest = prepare_ipix_cache(
        cli.ipix_dir,
        cli.cache_dir,
        rebuild=cli.rebuild_cache,
        verify_hashes=not cli.skip_cache_hash_verification,
    )
    protocol_payload = _protocol_payload(cli, source_path, cache_manifest)
    task_name = str(getattr(task_module, "GROUP_NAME", Path(source_script_name).stem))
    task_dir = cli.output_root / task_name
    write_json(task_dir / "detection_protocol.json", protocol_payload)
    if cli.prepare_only:
        print(f"[prepared] cache={cli.cache_dir} protocol={task_dir / 'detection_protocol.json'}")
        return 0

    planned = []
    for spec in runs:
        family_args = source_runner.DEEP_TRAIN_ARGS if spec["family"] == "deep" else source_runner.LLM_TRAIN_ARGS
        forecast_args = parse_main_args(source_runner.run_cli_args(task_module.COMMON_ARGS, family_args, spec))
        condition = experiment_condition(spec)
        if not _selected(cli.models, str(forecast_args.model)) or not _selected(cli.conditions, condition):
            continue
        for run_idx in range(int(forecast_args.itr)):
            result_dir = source_runner.result_dir_for_run(forecast_args, run_idx)
            checkpoint_path = result_dir / "checkpoints" / "checkpoint"
            complete = source_runner.is_result_complete(
                result_dir,
                forecast_args.train_epochs,
                require_test_horizon_summary=bool(int(forecast_args.save_full_curve_fig)),
            )
            planned.append((spec, forecast_args, run_idx, result_dir, checkpoint_path, complete))
    if not planned:
        raise ValueError("Model/condition filters selected no source runs.")

    missing = [item for item in planned if not item[4].exists() or (not item[5] and not cli.allow_incomplete)]
    print(
        f"[plan] task={task_name} selected={len(planned)} incomplete_or_missing={len(missing)} "
        f"cache_files={len(cache_manifest['files'])}",
        flush=True,
    )
    for _, args, run_idx, result_dir, checkpoint_path, complete in planned:
        print(
            f"[plan_run] model={args.model} itr={run_idx} complete={int(complete)} "
            f"checkpoint_exists={int(checkpoint_path.exists())} result={result_dir}",
            flush=True,
        )
    if cli.dry_run:
        return 0 if not missing else 2
    if missing:
        details = "\n".join(
            f"- model={item[1].model}, condition={experiment_condition(item[0])}, checkpoint={item[4]}, complete={item[5]}"
            for item in missing
        )
        raise FileNotFoundError(
            "Strict detection run requires every selected validation-best checkpoint and a completed source run:\n" + details
        )

    device = _select_device(cli.device)
    summaries: list[list[dict[str, object]]] = []
    for spec, forecast_args, run_idx, result_dir, checkpoint_path, _ in planned:
        summaries.append(
            run_one_checkpoint(
                cli,
                task_module,
                spec,
                forecast_args,
                result_dir,
                checkpoint_path,
                run_idx,
                cache_manifest,
                protocol_payload,
                device,
            )
        )
    compile_task_results(cli.output_root, task_name, summaries)
    print(f"[task_done] {task_name} | {task_dir / 'all_model_detection_metrics.csv'}", flush=True)
    return 0

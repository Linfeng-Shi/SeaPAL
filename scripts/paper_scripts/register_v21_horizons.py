from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from method.V21.audit_result_compatibility import audit_legacy_gated_run, audit_run
from method.V21.config import ModelConfig
from method.V21.data import adapted_loader
from method.V21.experiments import build_experiment
from method.V21.model import SeaClutterV21
from method.V21.run_experiment import parser as v21_parser
from scripts.paper_scripts.summarize_horizons_1_64 import (
    OUTPUT_DIR,
    calculate_rows,
    load_run_specs,
    read_json,
    replace_run_rows,
    write_data_artifacts,
    write_reports,
)


RUNS = (
    {
        "name": "task1_v21_t64_p64_bs62_seed2026",
        "args": ("--task", "task1"),
        "group": "radar_journal_2022_cross_range_bin_t64_p512",
        "task_number": 1,
        "task": "任务 1：跨距离单元泛化",
        "condition": "默认",
    },
    {
        "name": "task2_v21_sea4_to_sea5_t64_p64_bs62_seed2026",
        "args": ("--task", "task2", "--train-sea-state", "4", "--test-sea-states", "5"),
        "group": "radar_journal_cross_sea_state_ss45_t64_p512",
        "task_number": 2,
        "task": "任务 2：跨海况泛化",
        "condition": "训练 SS4，测试 SS5",
    },
    {
        "name": "task2_v21_sea5_to_sea4_t64_p64_bs62_seed2026",
        "args": ("--task", "task2", "--train-sea-state", "5", "--test-sea-states", "4"),
        "group": "radar_journal_cross_sea_state_ss45_t64_p512",
        "task_number": 2,
        "task": "任务 2：跨海况泛化",
        "condition": "训练 SS5，测试 SS4",
    },
    {
        "name": "task4_v21_sea4_t64_p64_bs62_seed2026",
        "args": ("--task", "task4", "--sea-states", "4"),
        "group": "radar_journal_few_shot_ss45_3settings_t64_p512_train20_val20_test60",
        "task_number": 4,
        "task": "任务 4：少样本海况预测",
        "condition": "SS4",
    },
    {
        "name": "task4_v21_sea5_t64_p64_bs62_seed2026",
        "args": ("--task", "task4", "--sea-states", "5"),
        "group": "radar_journal_few_shot_ss45_3settings_t64_p512_train20_val20_test60",
        "task_number": 4,
        "task": "任务 4：少样本海况预测",
        "condition": "SS5",
    },
    {
        "name": "task4_v21_sea4_5_t64_p64_bs62_seed2026",
        "args": ("--task", "task4", "--sea-states", "4,5"),
        "group": "radar_journal_few_shot_ss45_3settings_t64_p512_train20_val20_test60",
        "task_number": 4,
        "task": "任务 4：少样本海况预测",
        "condition": "SS4 + SS5",
    },
    {
        "name": "task5_v21_t64_p64_bs62_seed2026",
        "args": ("--task", "task5"),
        "group": "radar_journal_task5_original_time_split_t64_p512",
        "task_number": 5,
        "task": "任务 5：原始时间切分基线",
        "condition": "默认",
    },
)

FULL_PREDICTION_DIR = PROJECT_ROOT / "paper" / "paper" / "v21_results" / "task5_h1_64_predictions"
ANALYSIS_PREDICTION_DIR = (
    PROJECT_ROOT
    / "paper"
    / "paper"
    / "v21_results"
    / "task5_h1_64_predictions_analysis_4096"
)


def _model_config(configuration: dict[str, object]) -> ModelConfig:
    values = dict(configuration["config"]["ModelConfig"])
    values["texture_scales"] = tuple(values["texture_scales"])
    values["complex_lags"] = tuple(values["complex_lags"])
    values["llm_path"] = str(PROJECT_ROOT / "hf" / "gpt2")
    return ModelConfig(**values)


def _atomic_npz(path: Path, **arrays: np.ndarray) -> None:
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, **arrays)
    os.replace(temporary, path)


def _prediction_cache_path(run_dir: Path, legacy_gated: bool) -> Path:
    name = "legacy_gated_registration_cache.npz" if legacy_gated else "final_registration_cache.npz"
    return run_dir / name


def _load_prediction_cache(path: Path, checkpoint: Path):
    if not path.exists():
        return None
    stat = checkpoint.stat()
    with np.load(path) as payload:
        if int(payload["checkpoint_size"]) != stat.st_size:
            return None
        if int(payload["checkpoint_mtime_ns"]) != stat.st_mtime_ns:
            return None
        prediction = np.asarray(payload["prediction"], dtype=np.float32)
        target = np.asarray(payload["target"], dtype=np.float32)
        best_epoch = int(payload["best_epoch"])
    if prediction.shape != target.shape or prediction.ndim != 3 or prediction.shape[1:] != (64, 1):
        return None
    return prediction, target, best_epoch


def _write_prediction_cache(
    path: Path,
    checkpoint: Path,
    prediction: np.ndarray,
    target: np.ndarray,
    best_epoch: int,
) -> None:
    stat = checkpoint.stat()
    _atomic_npz(
        path,
        prediction=prediction.astype(np.float32, copy=False),
        target=target.astype(np.float32, copy=False),
        best_epoch=np.asarray(best_epoch, dtype=np.int64),
        checkpoint_size=np.asarray(stat.st_size, dtype=np.int64),
        checkpoint_mtime_ns=np.asarray(stat.st_mtime_ns, dtype=np.int64),
    )


def _update_manifest(path: Path, row: dict[str, object], model_name: str) -> None:
    rows = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    rows = [item for item in rows if item.get("model") != model_name]
    rows.append(row)
    temporary = path.with_suffix(".tmp.json")
    temporary.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _export_task5_predictions(
    prediction: np.ndarray,
    target: np.ndarray,
    run: dict[str, object],
    checkpoint: Path,
    model_name: str,
    output_root_name: str,
    require_baseline_alignment: bool,
) -> None:
    FULL_PREDICTION_DIR.mkdir(parents=True, exist_ok=True)
    ANALYSIS_PREDICTION_DIR.mkdir(parents=True, exist_ok=True)
    with np.load(FULL_PREDICTION_DIR / "LSTM.npz") as reference:
        reference_target = np.asarray(reference["true"], dtype=np.float32)
    aligned = prediction.shape == reference_target.shape and target.shape == reference_target.shape
    if require_baseline_alignment and not aligned:
        raise RuntimeError(
            "SeaPAL Task-5 export does not match the registered baseline shape: "
            f"prediction={prediction.shape}, target={target.shape}, reference={reference_target.shape}"
        )
    target_aligned = aligned and np.allclose(target, reference_target, rtol=0.0, atol=5e-6)
    if require_baseline_alignment and not target_aligned:
        raise RuntimeError("SeaPAL Task-5 targets are not aligned with the registered baseline targets")

    prediction = prediction.astype(np.float32, copy=False)
    target = target.astype(np.float32, copy=False)
    _atomic_npz(FULL_PREDICTION_DIR / f"{model_name}.npz", pred=prediction, true=target)
    full_row = {
        "model": model_name,
        "status": "exported",
        "pred_shape": list(prediction.shape),
        "true_shape": list(target.shape),
        "run_id": f"method/V21/{output_root_name}/{run['name']}",
        "checkpoint": str(checkpoint.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "alignment": {
            "current_formal_test_points": int(prediction.shape[0]),
            "reference_test_points": int(reference_target.shape[0]),
            "dropped_or_added_points": 0,
            "matches_retained_baseline_targets": bool(target_aligned),
        },
    }
    _update_manifest(FULL_PREDICTION_DIR / "manifest.json", full_row, model_name)

    count = 4096
    indices = np.linspace(0, prediction.shape[0] - 1, count).round().astype(np.int64)
    analysis_prediction = prediction[indices]
    analysis_target = target[indices]
    with np.load(ANALYSIS_PREDICTION_DIR / "LSTM.npz") as reference:
        reference_analysis_target = np.asarray(reference["true"], dtype=np.float32)
    analysis_aligned = (
        analysis_target.shape == reference_analysis_target.shape
        and np.allclose(analysis_target, reference_analysis_target, rtol=0.0, atol=5e-6)
    )
    if require_baseline_alignment and not analysis_aligned:
        raise RuntimeError("SeaPAL 4,096-window analysis subset is not aligned with the baseline subset")
    _atomic_npz(
        ANALYSIS_PREDICTION_DIR / f"{model_name}.npz",
        pred=analysis_prediction,
        true=analysis_target,
    )
    analysis_row = {
        **full_row,
        "source": "full_export_subset",
        "pred_shape": list(analysis_prediction.shape),
        "true_shape": list(analysis_target.shape),
        "alignment": {
            "full_sample_count": int(prediction.shape[0]),
            "selected_sample_count": count,
            "selection_rule": "evenly spaced indices including first and last test windows",
            "matches_retained_baseline_targets": bool(analysis_aligned),
        },
    }
    _update_manifest(ANALYSIS_PREDICTION_DIR / "manifest.json", analysis_row, model_name)


def _legacy_build_experiment(cli):
    source = (
        PROJECT_ROOT
        / "method"
        / "V21"
        / "outputs"
        / "formal_t64_p64_bs62_seed2026"
        / "experiments_for_retrain.py"
    )
    spec = importlib.util.spec_from_file_location("method.V21._legacy_experiments", source)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load archived experiment protocol from {source}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.build_experiment(cli)


@torch.inference_mode()
def _predict(
    run: dict[str, object],
    run_dir: Path,
    device: torch.device,
    legacy_gated: bool,
    eval_batch_size: int,
):
    cli = v21_parser().parse_args(
        [
            *run["args"],
            "--seq-len",
            "64",
            "--label-len",
            "64",
            "--pred-len",
            "64",
            "--batch-size",
            "62",
            "--eval-batch-size",
            str(eval_batch_size),
            "--seed",
            "2026",
            "--radar-journal-split-seed",
            "2026",
        ]
    )
    cli.project_root = str(PROJECT_ROOT)
    if legacy_gated and run["task_number"] in {1, 2, 4}:
        data, _ = _legacy_build_experiment(cli)
    else:
        data, _ = build_experiment(cli)
    evaluation = data.val if legacy_gated and run["task_number"] in {1, 4} else data.test
    adapted, loader = adapted_loader(evaluation, eval_batch_size, cli.seed, False)

    configuration = json.loads((run_dir / "configuration.json").read_text(encoding="utf-8"))
    model = SeaClutterV21(
        _model_config(configuration), legacy_query_gating=legacy_gated
    ).to(device)
    checkpoint = torch.load(run_dir / "checkpoints" / "best_mse.pt", map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model"], strict=True)
    model.eval()

    predictions: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    for cpu_batch in loader:
        batch = {name: value.to(device, non_blocking=True) for name, value in cpu_batch.items()}
        output = model(batch["x"], batch["meta"], batch["feature_affines"])
        predictions.append(output["prediction_dataset"].detach().float().cpu().numpy()[..., None])
        targets.append(batch["y"].detach().float().cpu().numpy()[..., None])
    if not predictions:
        raise RuntimeError(f"No test predictions were produced for {run['name']}")
    groups = np.asarray([group_id for group_id, _ in adapted.index_map], dtype=np.int64)
    return np.concatenate(predictions), np.concatenate(targets), groups, int(checkpoint["epoch"]) + 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Register V21 horizon metrics in outputs/H1_64")
    parser.add_argument("--variant", choices=("final", "legacy-gated"), default="final")
    parser.add_argument("--eval-batch-size", type=int, default=62)
    parser.add_argument(
        "--tasks",
        default="1,2,4,5",
        help="Comma-separated task numbers to register (default: 1,2,4,5)",
    )
    args = parser.parse_args(argv)
    if args.eval_batch_size < 1:
        raise ValueError("--eval-batch-size must be positive")
    selected_task_numbers = {int(value.strip()) for value in args.tasks.split(",") if value.strip()}
    selected_runs = [run for run in RUNS if int(run["task_number"]) in selected_task_numbers]
    if not selected_runs:
        raise ValueError("--tasks did not select any registered V21 runs")
    legacy_gated = args.variant == "legacy-gated"
    model_name = "SeaPAL-Gated" if legacy_gated else "SeaPAL"
    output_root = (
        PROJECT_ROOT
        / "method"
        / "V21"
        / "outputs"
        / (
            "formal_t64_p64_bs62_seed2026"
            if legacy_gated
            else "formal_direct_matched_t64_p64_bs62_seed2026"
        )
    )
    failures: list[str] = []
    for run in selected_runs:
        run_dir = output_root / str(run["name"])
        if not run_dir.is_dir():
            failures.append(f"{run['name']}: missing run directory")
            continue
        issues = audit_legacy_gated_run(run_dir) if legacy_gated else audit_run(run_dir)
        failures.extend(f"{run['name']}: {issue}" for issue in issues)
        if not legacy_gated and not (run_dir / "final_results.json").exists():
            failures.append(f"{run['name']}: missing final_results.json")
    if failures:
        raise RuntimeError("V21 registration aborted before modifying H1_64:\n" + "\n".join(failures))

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    new_horizon_rows: list[dict[str, object]] = []
    new_range_rows: list[dict[str, object]] = []
    v21_specs: list[dict[str, object]] = []
    task5_export: tuple[np.ndarray, np.ndarray, dict[str, object], Path] | None = None
    cache_paths: list[Path] = []
    for run in selected_runs:
        run_dir = output_root / str(run["name"])
        checkpoint = run_dir / "checkpoints" / "best_mse.pt"
        cache_path = _prediction_cache_path(run_dir, legacy_gated)
        cached = _load_prediction_cache(cache_path, checkpoint)
        if cached is None:
            prediction, target, group_ids, best_epoch = _predict(
                run, run_dir, device, legacy_gated, args.eval_batch_size
            )
            _write_prediction_cache(
                cache_path, checkpoint, prediction, target, best_epoch
            )
            source = "inference"
        else:
            prediction, target, best_epoch = cached
            source = "cache"
            cli = v21_parser().parse_args(
                [*run["args"], "--seq-len", "64", "--label-len", "64", "--pred-len", "64"]
            )
            cli.project_root = str(PROJECT_ROOT)
            data, _ = _legacy_build_experiment(cli) if legacy_gated and run["task_number"] in {1, 2, 4} else build_experiment(cli)
            evaluation = data.val if legacy_gated and run["task_number"] in {1, 4} else data.test
            group_ids = np.asarray([group_id for group_id, _ in evaluation.dataset.index_map], dtype=np.int64)
        cache_paths.append(cache_path)
        spec = {
            **run,
            "model": model_name,
            "best_epoch": best_epoch,
            "run_id": f"method/V21/{output_root.name}/{run['name']}",
            "checkpoint": checkpoint,
        }
        horizon_rows, range_rows = calculate_rows(spec, prediction, target, group_ids)
        new_horizon_rows.extend(horizon_rows)
        new_range_rows.extend(range_rows)
        v21_specs.append(spec)
        if run["task_number"] == 5:
            task5_export = (prediction, target, run, checkpoint)
        print(
            f"[evaluated] {run['name']} samples={prediction.shape[0]} "
            f"best_epoch={best_epoch} source={source}",
            flush=True,
        )
        del prediction, target
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    task5_selected = any(int(run["task_number"]) == 5 for run in selected_runs)
    if task5_selected:
        if task5_export is None:
            raise RuntimeError("Task-5 prediction export was not produced")
        _export_task5_predictions(
            *task5_export,
            model_name,
            output_root.name,
            not legacy_gated,
        )

    horizon_rows = read_json(OUTPUT_DIR / "horizon_1_64_metrics.json", [])
    range_rows = read_json(OUTPUT_DIR / "horizon_ranges_metrics.json", [])
    for spec in v21_specs:
        horizon_rows = replace_run_rows(
            horizon_rows,
            [row for row in new_horizon_rows if row["run_id"] == spec["run_id"]],
            spec["run_id"],
        )
        range_rows = replace_run_rows(
            range_rows,
            [row for row in new_range_rows if row["run_id"] == spec["run_id"]],
            spec["run_id"],
        )
    write_data_artifacts(horizon_rows, range_rows)
    baseline_specs = load_run_specs(set())
    validation_rows = read_json(OUTPUT_DIR / "validation_report.json", [])
    write_reports([*baseline_specs, *v21_specs], horizon_rows, range_rows, validation_rows)
    provenance = {
        "model": model_name,
        "variant": args.variant,
        "output_root": str(output_root.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "architecture": (
            "softmax-gated weighted sum of four 160-dimensional query states followed by Linear(160,6)"
            if legacy_gated
            else "concatenation of four 160-dimensional query states followed by Linear(640,6)"
        ),
        "manuscript_role": "final method" if legacy_gated else "direct-query comparison",
        "diagnostic_metric_protocol": (
            "Pearson is pooled after within-sequence centering; PSD-MAE is sample-weighted "
            "within-sequence Welch spectral-shape error with a 40 dB floor"
        ),
        "protocol_note": (
            "Archived checkpoints retain their original data splits; Task 1 and Task 4 use the archived "
            "held-out validation segments as evaluation segments."
            if legacy_gated
            else "Final matched evaluation protocol."
        ),
    }
    (OUTPUT_DIR / f"{model_name}_provenance.json").write_text(
        json.dumps(provenance, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    for cache_path in cache_paths:
        cache_path.unlink(missing_ok=True)
    print(f"[registered] {model_name} runs={len(v21_specs)} output={OUTPUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

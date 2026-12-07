import csv
import json
import math
import os
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_provider.data_factory import data_provider
from run_main import build_model
from utils.config_args import parse_main_args, set_seed
from utils.metrics import compute_forecast_metrics, spectrum_summary
from utils.tools import (
    _distribution_comment,
    _inverse_dataset_values,
    _local_region_summary,
    _select_zoom_centers,
    _spectrum_comment,
    _window_bounds,
    load_content,
    recursive_forecast,
    select_future_target,
)


OUTPUT_ROOTS = [
    PROJECT_ROOT
    / "outputs"
    / "radar_journal_2022_sea_state5_baselines_SCPNET_100_minmax_t64_p512",
    PROJECT_ROOT
    / "outputs"
    / "radar_journal_2022_sea_state5_baselines_LLM_pt100_t64_p512",
]

STATUS_FILES = [
    OUTPUT_ROOTS[0] / "baselines_status.jsonl",
    OUTPUT_ROOTS[1] / "baselines_ccfa_llm_status.jsonl",
]

REQUESTED_HORIZON_INDICES = [0, 32, 64, 128, 256, 512]
BEST_RE = re.compile(
    r"restored validation-best model.*?best_epoch=(\d+).*?best_val_mse=([0-9.+\-eE]+)"
)
BEST_EVAL_RE = re.compile(
    r"\[Best Model Evaluation\]\s+"
    r"val_mse=([0-9.+\-eE]+)\s+val_mae=([0-9.+\-eE]+)\s+val_rmse=([0-9.+\-eE]+).*?"
    r"test_mse=([0-9.+\-eE]+)\s+test_mae=([0-9.+\-eE]+)\s+test_rmse=([0-9.+\-eE]+)"
)


def json_safe(value):
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def parse_run_specs():
    specs = {}
    for status_path, output_root in zip(STATUS_FILES, OUTPUT_ROOTS):
        if not status_path.exists():
            raise FileNotFoundError(status_path)
        for line in status_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get("event") != "run_start":
                continue
            cmd = record.get("cmd") or []
            run_main_idx = None
            for idx, token in enumerate(cmd):
                if str(token).replace("\\", "/").endswith("run_main.py"):
                    run_main_idx = idx
                    break
            if run_main_idx is None:
                continue
            raw_args = cmd[run_main_idx + 1 :]
            args = parse_main_args(raw_args)
            args.num_workers = 0
            args.save_full_curve_fig = 0
            key = (str(output_root), str(args.model), str(args.model_comment))
            specs[key] = {
                "output_root": output_root,
                "args": args,
                "run": record.get("run", ""),
                "model": record.get("model", args.model),
            }
    return list(specs.values())


def locate_run_dir(output_root, args):
    pattern = (
        f"RadarJournal_{args.model}*"
        f"_sl{int(args.seq_len)}_ll{int(args.label_len)}_pl{int(args.pred_len)}"
        f"_pi{int(args.use_prediction_as_input)}_ps{int(args.predict_stride)}_*"
    )
    matches = sorted([path for path in output_root.glob(pattern) if path.is_dir()])
    if not matches:
        raise FileNotFoundError(f"No run directory matched {pattern} under {output_root}")
    if len(matches) > 1:
        matches = sorted(matches, key=lambda path: path.stat().st_mtime)
    return matches[-1]


def parse_best_info(run_dir):
    logs = sorted(run_dir.glob("train_*.log"))
    info = {
        "best_epoch": None,
        "best_val_mse": None,
        "log_val_mse": None,
        "log_val_mae": None,
        "log_val_rmse": None,
        "log_test_mse": None,
        "log_test_mae": None,
        "log_test_rmse": None,
    }
    if not logs:
        return info
    text = logs[-1].read_text(encoding="utf-8", errors="ignore")
    best_matches = list(BEST_RE.finditer(text))
    eval_matches = list(BEST_EVAL_RE.finditer(text))
    if best_matches:
        match = best_matches[-1]
        info["best_epoch"] = int(match.group(1))
        info["best_val_mse"] = float(match.group(2))
    if eval_matches:
        match = eval_matches[-1]
        (
            info["log_val_mse"],
            info["log_val_mae"],
            info["log_val_rmse"],
            info["log_test_mse"],
            info["log_test_mae"],
            info["log_test_rmse"],
        ) = [float(value) for value in match.groups()]
    return info


def prepare_args_and_data(args):
    args.root_path = str((PROJECT_ROOT / args.root_path).resolve()) if not Path(args.root_path).is_absolute() else args.root_path
    if getattr(args, "llm_model_path", "") and not Path(args.llm_model_path).is_absolute():
        args.llm_model_path = str((PROJECT_ROOT / args.llm_model_path).resolve())
    set_seed(args.seed)
    train_data, _ = data_provider(args, "train")
    test_data, test_loader = data_provider(args, "test")
    if hasattr(train_data, "enc_in"):
        args.enc_in = train_data.enc_in
        args.c_out = getattr(train_data, "output_dim", train_data.enc_in)
        args.dec_in = args.c_out
        args.target_idx = getattr(train_data, "target_idx", args.target_idx)
        args.feature_cols = getattr(train_data, "feature_cols", [])
        args.output_indices = getattr(train_data, "output_indices", [])
        args.output_cols = getattr(train_data, "output_cols", [])
    args.content = load_content(args)
    return test_data, test_loader


def collect_predictions(args, model, test_loader, device):
    pred_chunks = []
    true_chunks = []
    model.eval()
    with torch.no_grad():
        for batch_x, batch_y, batch_x_mark, batch_y_mark in test_loader:
            batch_x = batch_x.float().to(device)
            batch_y = batch_y.float().to(device)
            batch_x_mark = batch_x_mark.float().to(device)
            batch_y_mark = batch_y_mark.float().to(device)
            outputs = recursive_forecast(args, model, batch_x, batch_x_mark, batch_y_mark)
            target_y = select_future_target(args, batch_y, outputs.shape[1])
            pred_chunks.append(outputs.detach().float().cpu().numpy())
            true_chunks.append(target_y.detach().float().cpu().numpy())
    if not pred_chunks:
        raise RuntimeError("No test predictions were produced.")
    return np.concatenate(pred_chunks, axis=0), np.concatenate(true_chunks, axis=0)


def analyze_curve(true_values, pred_values):
    zoom_window = max(80, min(240, len(true_values) // 8 if len(true_values) > 0 else 80))
    peak_center, fluct_center = _select_zoom_centers(true_values, pred_values, zoom_window)
    peak_start, peak_end = _window_bounds(len(true_values), peak_center, zoom_window)
    fluct_start, fluct_end = _window_bounds(len(true_values), fluct_center, zoom_window)
    peak_summary = _local_region_summary(true_values, pred_values, peak_start, peak_end)
    fluct_summary = _local_region_summary(true_values, pred_values, fluct_start, fluct_end)
    true_spec = spectrum_summary(true_values)
    pred_spec = spectrum_summary(pred_values)
    return peak_summary, fluct_summary, true_spec, pred_spec


def run():
    os.chdir(PROJECT_ROOT)
    out_dir = PROJECT_ROOT / "outputs"
    json_path = out_dir / "radar_journal_2022_selected_horizon_full_curve_analysis.json"
    csv_path = out_dir / "radar_journal_2022_selected_horizon_full_curve_analysis.csv"
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[Device] {device}", flush=True)

    rows = []
    specs = parse_run_specs()
    for spec in specs:
        args = spec["args"]
        run_dir = locate_run_dir(spec["output_root"], args)
        checkpoint = run_dir / "checkpoints" / "checkpoint"
        if not checkpoint.exists():
            raise FileNotFoundError(checkpoint)
        best_info = parse_best_info(run_dir)
        print(f"[Run] {run_dir.name} checkpoint={checkpoint}", flush=True)

        test_data, test_loader = prepare_args_and_data(args)
        model = build_model(args).to(device)
        state = torch.load(str(checkpoint), map_location=device)
        model.load_state_dict(state)
        pred_norm, true_norm = collect_predictions(args, model, test_loader, device)
        horizon = int(pred_norm.shape[1])

        for requested_hidx in REQUESTED_HORIZON_INDICES:
            effective_hidx = min(max(int(requested_hidx), 0), max(horizon - 1, 0))
            pred_h = _inverse_dataset_values(test_data, pred_norm[:, effective_hidx, :])
            true_h = _inverse_dataset_values(test_data, true_norm[:, effective_hidx, :])
            metrics = compute_forecast_metrics(pred_h, true_h, peak_quantile=0.90, acf_max_lag=64)
            focus_true = np.asarray(true_h[:, 0], dtype=float)
            focus_pred = np.asarray(pred_h[:, 0], dtype=float)
            peak_summary, fluct_summary, true_spec, pred_spec = analyze_curve(focus_true, focus_pred)
            row = {
                "group": spec["output_root"].name,
                "run_dir": str(run_dir),
                "model": str(args.model),
                "model_comment": str(args.model_comment),
                "display_name": run_dir.name.split("_sl")[0].replace("RadarJournal_", ""),
                "best_checkpoint_epoch": best_info.get("best_epoch"),
                "best_val_mse_norm": best_info.get("best_val_mse"),
                "log_test_mse_norm": best_info.get("log_test_mse"),
                "log_test_mae_norm": best_info.get("log_test_mae"),
                "log_test_rmse_norm": best_info.get("log_test_rmse"),
                "requested_horizon_index": int(requested_hidx),
                "effective_horizon_index": int(effective_hidx),
                "horizon_step": int(effective_hidx + 1),
                "num_points": int(metrics.get("num_points", 0)),
                "mae": float(metrics.get("mae", math.nan)),
                "mse": float(metrics.get("mse", math.nan)),
                "rmse": float(metrics.get("rmse", math.nan)),
                "pearson": float(metrics.get("pearson", math.nan)),
                "peak_mae": float(metrics.get("peak_mae", math.nan)),
                "spectral_mae_db": float(metrics.get("spectral_mae_db", math.nan)),
                "acf_mae": float(metrics.get("acf_mae", math.nan)),
                "skew_true": float(metrics.get("skew_true", math.nan)),
                "skew_pred": float(metrics.get("skew_pred", math.nan)),
                "skew_diff": float(metrics.get("skew_diff", math.nan)),
                "kurt_true": float(metrics.get("kurt_true", math.nan)),
                "kurt_pred": float(metrics.get("kurt_pred", math.nan)),
                "kurt_diff": float(metrics.get("kurt_diff", math.nan)),
                "distribution_comment": _distribution_comment(metrics),
                "peak_window": [int(peak_summary["start"]), int(peak_summary["end"])],
                "peak_local_mae": float(peak_summary.get("mae", math.nan)),
                "peak_local_pearson": float(peak_summary.get("pearson", math.nan)),
                "true_peak": float(peak_summary.get("peak_true", math.nan)),
                "pred_at_peak": float(peak_summary.get("peak_pred", math.nan)),
                "peak_abs_error": float(peak_summary.get("peak_abs_error", math.nan)),
                "fluct_window": [int(fluct_summary["start"]), int(fluct_summary["end"])],
                "fluct_local_mae": float(fluct_summary.get("mae", math.nan)),
                "fluct_local_pearson": float(fluct_summary.get("pearson", math.nan)),
                "fluct_slope_corr": float(fluct_summary.get("slope_corr", math.nan)),
                "true_peak_freq": float(true_spec.get("peak_freq", math.nan)),
                "pred_peak_freq": float(pred_spec.get("peak_freq", math.nan)),
                "true_bandwidth": float(true_spec.get("bandwidth", math.nan)),
                "pred_bandwidth": float(pred_spec.get("bandwidth", math.nan)),
                "spectrum_comment": _spectrum_comment(true_spec, pred_spec),
            }
            rows.append(row)
            print(
                f"  hidx={requested_hidx} effective={effective_hidx} "
                f"MAE={row['mae']:.3f} RMSE={row['rmse']:.3f} "
                f"Pearson={row['pearson']:.4f}",
                flush=True,
            )

        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    with json_path.open("w", encoding="utf-8") as f:
        json.dump(json_safe(rows), f, ensure_ascii=False, indent=2)

    fieldnames = list(rows[0].keys()) if rows else []
    written_csv_path = csv_path
    try:
        csv_file = written_csv_path.open("w", newline="", encoding="utf-8-sig")
    except PermissionError:
        suffix = datetime.now().strftime("%Y%m%d_%H%M%S")
        written_csv_path = csv_path.with_name(f"{csv_path.stem}_{suffix}{csv_path.suffix}")
        csv_file = written_csv_path.open("w", newline="", encoding="utf-8-sig")
    with csv_file as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(json_safe(row))

    print(f"[Wrote] {json_path}", flush=True)
    print(f"[Wrote] {written_csv_path}", flush=True)


if __name__ == "__main__":
    run()

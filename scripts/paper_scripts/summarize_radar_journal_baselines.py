import argparse
import csv
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_provider.dataset_radar_journal import Dataset_RadarJournal
from run_main import build_model
from utils.config_args import parse_main_args, set_seed
from utils.tools import load_content, recursive_forecast, select_future_target


DEFAULT_OUTPUTS_ROOT = PROJECT_ROOT / "outputs" / "radar_journal_2022_sea_state5_baselines_SCPNET_32_8_minmax_t100_p100"

LOADER_KWARGS = {
    "radar_journal_feature_set": "iq_history",
    "radar_journal_train_ratio": 0.7,
    "radar_journal_val_ratio": 0.15,
    "radar_journal_sequence_mode": "range_bin",
    "radar_journal_split_context": "independent",
    "radar_journal_roll_window": 16,
    "radar_journal_lag_list": "1,2,3,5,10,20",
    "radar_journal_range_bins": "",
    "clutter_only": 1,
    "scaler_type": "minmax",
}

RUN_DIR_RE = re.compile(
    r"^RadarJournal_(?P<model>.+)_sl(?P<seq_len>\d+)_ll(?P<label_len>\d+)_"
    r"pl(?P<pred_len>\d+)_pi(?P<use_prediction_as_input>\d+)_ps(?P<predict_stride>\d+)_"
)
SETTING_RE = re.compile(r"\[Run \d+/\d+\]\s+setting:\s+(\S+)")
BEST_RESTORED_RE = re.compile(r"restored validation-best model.*?best_epoch=(\d+).*?best_val_mse=([0-9.+\-eE]+)")
BEST_ANY_RE = re.compile(r"\[Best Checkpoint\].*?best_epoch=(\d+)\s+best_val_mse=([0-9.+\-eE]+)")
BEST_EVAL_RE = re.compile(
    r"\[Best Model Evaluation\]\s+"
    r"val_mse=([0-9.+\-eE]+)\s+val_mae=([0-9.+\-eE]+)\s+val_rmse=([0-9.+\-eE]+)\s+"
    r"test_mse=([0-9.+\-eE]+)\s+test_mae=([0-9.+\-eE]+)\s+test_rmse=([0-9.+\-eE]+)"
)
BEST_EVAL_INV_RE = re.compile(
    r"\[Best Model Evaluation\]\[inverse\]\s+"
    r"val_mse=([0-9.+\-eE]+)\s+val_mae=([0-9.+\-eE]+)\s+val_rmse=([0-9.+\-eE]+)\s+"
    r"test_mse=([0-9.+\-eE]+)\s+test_mae=([0-9.+\-eE]+)\s+test_rmse=([0-9.+\-eE]+)"
)
DATA_SAMPLES_RE = re.compile(r"\[Data\]\s+train/val/test samples:\s+(\d+)/(\d+)/(\d+)")
CONFIG_RE = re.compile(
    r"\[Config\]\s+bs=(\d+),\s+eval_bs=(\d+),\s+seq/label/pred=(\d+)/(\d+)/(\d+),"
    r"\s+lr=([0-9.+\-eE]+),(?:\s+weight_decay=([0-9.+\-eE]+),)?"
    r"\s+precision=([^,]+),\s+lradj=([^,]+),\s+log_interval=(\d+)"
)
LLM_RE = re.compile(r"\[LLM\]\s+llm_model=([^|]+)\|\s+llm_model_path=([^|]+)\|\s+llm_layers=(\d+)\s+\|\s+llm_dim=(\d+)")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Summarize normalized best-checkpoint metrics for the RadarJournal sea-state-5 baseline folder."
    )
    parser.add_argument("--outputs-root", type=Path, default=DEFAULT_OUTPUTS_ROOT)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--eval-batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--include-partial", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")
    return parser.parse_args()


def repo_path(path):
    path = Path(path)
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT.resolve()))
    except ValueError:
        return str(path)


def maybe_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def cli_list_to_dict(raw_args):
    values = {}
    idx = 0
    raw_args = list(raw_args or [])
    while idx < len(raw_args):
        token = str(raw_args[idx])
        if not token.startswith("--"):
            idx += 1
            continue
        key = token[2:].replace("-", "_")
        if idx + 1 < len(raw_args) and not str(raw_args[idx + 1]).startswith("--"):
            values[key] = str(raw_args[idx + 1])
            idx += 2
        else:
            values[key] = "1"
            idx += 1
    return values


def load_configured_run_args(root):
    config_path = Path(root) / "baselines_config.json"
    if not config_path.exists():
        return {}
    payload = json.loads(config_path.read_text(encoding="utf-8"))
    base_values = cli_list_to_dict(payload.get("base_args", []))
    runs = {}
    for spec in payload.get("runs", []):
        model = str(spec.get("model", "")).strip()
        if not model:
            continue
        values = dict(base_values)
        values.update(cli_list_to_dict(spec.get("extra_args", [])))
        values["model"] = model
        values["model_comment"] = str(spec.get("name") or model_comment(model))
        runs[model] = values
    return runs


def parse_setting_fields(setting):
    values = {}
    patterns = {
        "d_model": r"_dm(\d+)_",
        "n_heads": r"_nh(\d+)_",
        "e_layers": r"_el(\d+)_",
        "d_layers": r"_dl(\d+)_",
        "d_ff": r"_df(\d+)_",
        "factor": r"_fc(\d+)_",
        "embed": r"_eb([^_]+)_",
    }
    for key, pattern in patterns.items():
        match = re.search(pattern, setting)
        if match:
            values[key] = match.group(1)
    return values


def parse_run_dir(run_dir):
    match = RUN_DIR_RE.match(run_dir.name)
    if not match:
        return None

    log_paths = sorted(run_dir.glob("train_*.log"))
    log_text = log_paths[-1].read_text(encoding="utf-8", errors="ignore") if log_paths else ""

    info = {
        "model": match.group("model"),
        "seq_len": int(match.group("seq_len")),
        "label_len": int(match.group("label_len")),
        "pred_len": int(match.group("pred_len")),
        "use_prediction_as_input": int(match.group("use_prediction_as_input")),
        "predict_stride": int(match.group("predict_stride")),
        "run_dir": run_dir,
        "log_path": log_paths[-1] if log_paths else None,
        "checkpoint": run_dir / "checkpoints" / "checkpoint",
        "run_done": "[Run Done]" in log_text,
        "has_best_eval": False,
        "partial": True,
    }

    setting_match = SETTING_RE.search(log_text)
    info["setting"] = setting_match.group(1) if setting_match else ""
    info.update(parse_setting_fields(info["setting"]))

    sample_match = DATA_SAMPLES_RE.search(log_text)
    if sample_match:
        info["train_samples"] = int(sample_match.group(1))
        info["val_samples"] = int(sample_match.group(2))
        info["test_samples"] = int(sample_match.group(3))

    config_match = CONFIG_RE.search(log_text)
    if config_match:
        info["batch_size"] = int(config_match.group(1))
        info["eval_batch_size"] = int(config_match.group(2))
        info["learning_rate"] = float(config_match.group(6))
        info["weight_decay"] = maybe_float(config_match.group(7))
        info["precision"] = config_match.group(8).strip()
        info["lradj"] = config_match.group(9).strip()
        info["log_interval"] = int(config_match.group(10))

    llm_match = LLM_RE.search(log_text)
    if llm_match:
        info["llm_model"] = llm_match.group(1).strip()
        info["llm_model_path"] = llm_match.group(2).strip()
        info["llm_layers"] = int(llm_match.group(3))
        info["llm_dim"] = int(llm_match.group(4))

    best_matches = list(BEST_RESTORED_RE.finditer(log_text)) or list(BEST_ANY_RE.finditer(log_text))
    if best_matches:
        info["best_epoch"] = int(best_matches[-1].group(1))
        info["best_val_mse"] = float(best_matches[-1].group(2))

    eval_matches = list(BEST_EVAL_RE.finditer(log_text))
    if eval_matches:
        values = [float(v) for v in eval_matches[-1].groups()]
        keys = ["val_mse", "val_mae", "val_rmse", "test_mse", "test_mae", "test_rmse"]
        info.update(dict(zip(keys, values)))
        info["has_best_eval"] = True

    inv_matches = list(BEST_EVAL_INV_RE.finditer(log_text))
    if inv_matches:
        values = [float(v) for v in inv_matches[-1].groups()]
        keys = [
            "val_mse_inverse",
            "val_mae_inverse",
            "val_rmse_inverse",
            "test_mse_inverse",
            "test_mae_inverse",
            "test_rmse_inverse",
        ]
        info.update(dict(zip(keys, values)))

    info["partial"] = not (info["run_done"] and info["has_best_eval"])
    return info


def model_comment(model):
    return {
        "AR": "ar",
        "DLinear": "dlinear",
        "LSTM": "lstm",
        "Autoformer": "autoformer",
        "iTransformer": "itransformer",
        "TimeMixer": "timemixer",
        "TimeXer": "timexer",
        "TimeLLM": "timellm",
    }.get(model, str(model).lower())


def infer_train_stride(info):
    if int(info.get("predict_stride", 1)) == 100 and int(info.get("train_samples", 10**9)) < 10000:
        return 500
    return 1


def build_eval_args(info, cli_args, configured_values=None):
    values = dict(configured_values or {})
    if not values:
        values = {
        "data": "RadarJournal",
        "root_path": str((PROJECT_ROOT / "dataset" / "sea_clutter").resolve()),
        "data_path": "radar_journal_all_sea_states/sea_state5/20221112180016_stare_HH/radar_journal_2022_20221112180016_HH_T1_seaclutter.csv",
        "features": "S",
        "target": "amplitude",
        "enc_in": "1",
        "dec_in": "1",
        "c_out": "1",
        "target_idx": "0",
        "freq": "h",
        "seq_len": str(info["seq_len"]),
        "label_len": str(info["label_len"]),
        "pred_len": str(info["pred_len"]),
        "use_prediction_as_input": str(info["use_prediction_as_input"]),
        "predict_stride": str(info["predict_stride"]),
        "train_stride": str(infer_train_stride(info)),
        "save_full_curve_fig": "0",
        "full_curve_interval": "5",
        "save_log": "0",
        "log_interval": str(info.get("log_interval", 100)),
        "output_dir": str(cli_args.outputs_root.resolve()),
        "learning_rate": str(info.get("learning_rate", 0.0001)),
        "train_epochs": "50",
        "batch_size": str(info.get("batch_size", 32)),
        "eval_batch_size": str(cli_args.eval_batch_size or info.get("eval_batch_size", 128)),
        "model_id": "RadarJournal2022_HH_SeaState5",
        "model": info["model"],
        "model_comment": model_comment(info["model"]),
        "num_workers": str(cli_args.num_workers),
        }
    values.update({
        "model": info["model"],
        "model_comment": values.get("model_comment", model_comment(info["model"])),
        "save_full_curve_fig": "0",
        "save_log": "0",
        "output_dir": str(cli_args.outputs_root.resolve()),
        "num_workers": str(cli_args.num_workers),
    })
    if cli_args.eval_batch_size is not None:
        values["eval_batch_size"] = str(cli_args.eval_batch_size)
    for key in ["d_model", "n_heads", "e_layers", "d_layers", "d_ff", "factor", "embed"]:
        if key in info:
            values[key] = str(info[key])

    raw = []
    for key, value in values.items():
        raw.extend([f"--{key}", str(value)])
    parsed = parse_main_args(raw)
    if not Path(parsed.root_path).is_absolute():
        parsed.root_path = str((PROJECT_ROOT / parsed.root_path).resolve())
    if not Path(parsed.output_dir).is_absolute():
        parsed.output_dir = str((PROJECT_ROOT / parsed.output_dir).resolve())
    return parsed


def apply_dataset_meta(args, dataset):
    args.enc_in = dataset.enc_in
    args.c_out = getattr(dataset, "output_dim", dataset.enc_in)
    args.dec_in = args.c_out
    args.target_idx = getattr(dataset, "target_idx", args.target_idx)
    args.feature_cols = getattr(dataset, "feature_cols", [])
    args.output_indices = getattr(dataset, "output_indices", [])
    args.output_cols = getattr(dataset, "output_cols", [])


def make_loader(args, flag, batch_size, num_workers):
    dataset = Dataset_RadarJournal(
        root_path=args.root_path,
        data_path=args.data_path,
        flag=flag,
        size=[args.seq_len, args.label_len, args.pred_len],
        features=args.features,
        target=args.target,
        scale=bool(getattr(args, "scale", 1)),
        timeenc=0 if args.embed != "timeF" else 1,
        freq=args.freq,
        percent=args.percent,
        seasonal_patterns=args.seasonal_patterns,
        train_stride=getattr(args, "train_stride", 1),
        output_dim=getattr(args, "c_out", None),
        predict_stride=getattr(args, "predict_stride", 1),
        **LOADER_KWARGS,
    )
    apply_dataset_meta(args, dataset)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        drop_last=False,
    )
    return dataset, loader


def cached_loaders(args, batch_size, num_workers, cache):
    key = (
        str(args.root_path),
        str(args.data_path),
        str(args.features),
        str(args.target),
        int(args.seq_len),
        int(args.label_len),
        int(args.pred_len),
        int(args.use_prediction_as_input),
        int(args.predict_stride),
        int(batch_size),
        int(num_workers),
    )
    if key not in cache:
        print(
            f"[Data] building cached val/test loaders for sl={args.seq_len} "
            f"pl={args.pred_len} ps={args.predict_stride}",
            flush=True,
        )
        val_data, val_loader = make_loader(args, "val", batch_size, num_workers)
        test_data, test_loader = make_loader(args, "test", batch_size, num_workers)
        cache[key] = {
            "val_data": val_data,
            "val_loader": val_loader,
            "test_data": test_data,
            "test_loader": test_loader,
        }
        print(
            f"[Data] cached ps={args.predict_stride}: val={len(val_data)} test={len(test_data)}",
            flush=True,
        )
    else:
        apply_dataset_meta(args, cache[key]["val_data"])
        print(f"[Data] reusing cached loaders for ps={args.predict_stride}", flush=True)
    return cache[key]["val_loader"], cache[key]["test_loader"]


def load_model(args, checkpoint, device):
    args.content = load_content(args)
    model = build_model(args).to(device)
    state_dict = torch.load(str(checkpoint), map_location=device)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def collect_predictions(args, loader, model, device, model_name, split):
    pred_chunks = []
    true_chunks = []
    total_batches = len(loader)
    with torch.no_grad():
        for batch_idx, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(loader, start=1):
            batch_x = batch_x.float().to(device)
            batch_y = batch_y.float().to(device)
            batch_x_mark = batch_x_mark.float().to(device)
            batch_y_mark = batch_y_mark.float().to(device)

            outputs = recursive_forecast(args, model, batch_x, batch_x_mark, batch_y_mark)
            target_y = select_future_target(args, batch_y, outputs.shape[1])
            pred_chunks.append(outputs.detach().float().cpu().numpy())
            true_chunks.append(target_y.detach().float().cpu().numpy())
            if batch_idx == 1 or batch_idx % 500 == 0 or batch_idx == total_batches:
                print(
                    f"[Progress] model={model_name} split={split} batch={batch_idx}/{total_batches}",
                    flush=True,
                )
    if not pred_chunks:
        raise RuntimeError("No predictions were produced.")
    return np.concatenate(pred_chunks, axis=0), np.concatenate(true_chunks, axis=0)


def as_2d(values):
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim == 1:
        return arr.reshape(-1, 1)
    if arr.ndim == 2:
        return arr
    return arr.reshape(-1, arr.shape[-1])


def safe_mean(values):
    values = [float(v) for v in values if np.isfinite(v)]
    return float(np.mean(values)) if values else math.nan


def moment_skewness(values):
    x = np.asarray(values, dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.size < 3:
        return math.nan
    std = float(np.std(x))
    if std <= 1e-12:
        return 0.0
    z = (x - float(np.mean(x))) / std
    return float(np.mean(z ** 3))


def moment_kurtosis(values):
    x = np.asarray(values, dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.size < 4:
        return math.nan
    std = float(np.std(x))
    if std <= 1e-12:
        return 0.0
    z = (x - float(np.mean(x))) / std
    return float(np.mean(z ** 4) - 3.0)


def fft_autocorr(values, max_lag=64):
    x = np.asarray(values, dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.size < 4:
        return np.array([], dtype=np.float64)
    x = x - float(np.mean(x))
    denom = float(np.dot(x, x))
    if denom <= 1e-12:
        return np.array([], dtype=np.float64)
    max_lag = max(1, min(int(max_lag), x.size - 1))
    n_fft = 1 << (2 * x.size - 1).bit_length()
    freq = np.fft.rfft(x, n=n_fft)
    corr = np.fft.irfft(freq * np.conjugate(freq), n=n_fft)[: max_lag + 1]
    return corr / max(corr[0], 1e-12)


def power_db(values):
    x = np.asarray(values, dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.size < 8:
        return np.array([], dtype=np.float64)
    x = x - float(np.mean(x))
    window = np.hanning(x.size)
    power = np.abs(np.fft.rfft(x * window)) ** 2
    return 10.0 * np.log10(power + 1e-12)


def diagnostic_metrics(pred, true, peak_quantile=0.90, acf_max_lag=64):
    pred = as_2d(pred)
    true = as_2d(true)
    if pred.shape != true.shape:
        raise ValueError(f"pred and true must share shape, got {pred.shape} vs {true.shape}")

    metric_lists = {
        "mae": [],
        "mse": [],
        "rmse": [],
        "smape": [],
        "pearson": [],
        "peak_mae": [],
        "peak_rmse": [],
        "spectral_mae_db": [],
        "acf_mae": [],
        "skew_true": [],
        "skew_pred": [],
        "kurt_true": [],
        "kurt_pred": [],
    }
    valid_points = 0

    for channel in range(true.shape[1]):
        y_pred = pred[:, channel]
        y_true = true[:, channel]
        mask = np.isfinite(y_pred) & np.isfinite(y_true)
        y_pred = y_pred[mask]
        y_true = y_true[mask]
        if y_true.size == 0:
            continue
        valid_points += int(y_true.size)
        err = y_pred - y_true
        mse = float(np.mean(err ** 2))
        mae = float(np.mean(np.abs(err)))
        metric_lists["mse"].append(mse)
        metric_lists["mae"].append(mae)
        metric_lists["rmse"].append(float(math.sqrt(max(mse, 0.0))))

        denom = np.abs(y_true) + np.abs(y_pred)
        smape = np.full_like(denom, np.nan, dtype=np.float64)
        good = denom > 1e-8
        smape[good] = 2.0 * np.abs(err[good]) / denom[good]
        metric_lists["smape"].append(float(np.nanmean(smape)))

        std_true = float(np.std(y_true))
        std_pred = float(np.std(y_pred))
        if y_true.size > 2 and std_true > 1e-12 and std_pred > 1e-12:
            metric_lists["pearson"].append(float(np.corrcoef(y_true, y_pred)[0, 1]))

        threshold = float(np.quantile(np.abs(y_true), float(peak_quantile)))
        peak_mask = np.abs(y_true) >= threshold
        if np.any(peak_mask):
            peak_err = err[peak_mask]
            peak_mse = float(np.mean(peak_err ** 2))
            metric_lists["peak_mae"].append(float(np.mean(np.abs(peak_err))))
            metric_lists["peak_rmse"].append(float(math.sqrt(max(peak_mse, 0.0))))

        true_power = power_db(y_true)
        pred_power = power_db(y_pred)
        n = min(true_power.size, pred_power.size)
        if n > 0:
            metric_lists["spectral_mae_db"].append(float(np.mean(np.abs(true_power[:n] - pred_power[:n]))))

        acf_true = fft_autocorr(y_true, max_lag=acf_max_lag)
        acf_pred = fft_autocorr(y_pred, max_lag=acf_max_lag)
        n = min(acf_true.size, acf_pred.size)
        if n > 0:
            metric_lists["acf_mae"].append(float(np.mean(np.abs(acf_true[:n] - acf_pred[:n]))))

        metric_lists["skew_true"].append(moment_skewness(y_true))
        metric_lists["skew_pred"].append(moment_skewness(y_pred))
        metric_lists["kurt_true"].append(moment_kurtosis(y_true))
        metric_lists["kurt_pred"].append(moment_kurtosis(y_pred))

    out = {key: safe_mean(values) for key, values in metric_lists.items()}
    out["skew_diff"] = (
        abs(out["skew_pred"] - out["skew_true"])
        if np.isfinite(out["skew_pred"]) and np.isfinite(out["skew_true"])
        else math.nan
    )
    out["kurt_diff"] = (
        abs(out["kurt_pred"] - out["kurt_true"])
        if np.isfinite(out["kurt_pred"]) and np.isfinite(out["kurt_true"])
        else math.nan
    )
    out["num_points"] = int(valid_points)
    return out


def metric_rows(info, split, pred, true):
    err = pred - true
    mse_h = np.mean(err * err, axis=(0, 2))
    mae_h = np.mean(np.abs(err), axis=(0, 2))
    rmse_h = np.sqrt(np.maximum(mse_h, 0.0))
    rows = []
    dist_rows = []
    for idx in range(pred.shape[1]):
        h_pred = pred[:, idx, :]
        h_true = true[:, idx, :]
        dist = diagnostic_metrics(h_pred, h_true, peak_quantile=0.90, acf_max_lag=64)
        common = {
            "model": info["model"],
            "split": split,
            "horizon": idx + 1,
            "horizon_index": idx,
            "count": int(err[:, idx, :].size),
            "run_dir": info["run_dir"].name,
            "partial": bool(info.get("partial", False)),
            "predict_stride": int(info["predict_stride"]),
            "best_epoch": info.get("best_epoch", ""),
        }
        rows.append({
            **common,
            "mse": float(mse_h[idx]),
            "mae": float(mae_h[idx]),
            "rmse": float(rmse_h[idx]),
        })
        dist_rows.append({
            **common,
            "mse": float(dist.get("mse", math.nan)),
            "mae": float(dist.get("mae", math.nan)),
            "rmse": float(dist.get("rmse", math.nan)),
            "smape": float(dist.get("smape", math.nan)),
            "pearson": float(dist.get("pearson", math.nan)),
            "peak_mae": float(dist.get("peak_mae", math.nan)),
            "peak_rmse": float(dist.get("peak_rmse", math.nan)),
            "spectral_mae_db": float(dist.get("spectral_mae_db", math.nan)),
            "acf_mae": float(dist.get("acf_mae", math.nan)),
            "skew_true": float(dist.get("skew_true", math.nan)),
            "skew_pred": float(dist.get("skew_pred", math.nan)),
            "skew_diff": float(dist.get("skew_diff", math.nan)),
            "kurt_true": float(dist.get("kurt_true", math.nan)),
            "kurt_pred": float(dist.get("kurt_pred", math.nan)),
            "kurt_diff": float(dist.get("kurt_diff", math.nan)),
            "num_points": int(dist.get("num_points", 0)),
        })

    total_mse = float(np.mean(err * err))
    total_mae = float(np.mean(np.abs(err)))
    total_rmse = float(math.sqrt(max(total_mse, 0.0)))
    dist_by_h_mean = {}
    for key in [
        "smape",
        "pearson",
        "peak_mae",
        "peak_rmse",
        "spectral_mae_db",
        "acf_mae",
        "skew_diff",
        "kurt_diff",
    ]:
        vals = [row[key] for row in dist_rows if np.isfinite(row[key])]
        dist_by_h_mean[key] = float(np.mean(vals)) if vals else math.nan
    overall = {
        "model": info["model"],
        "split": split,
        "mse": total_mse,
        "mae": total_mae,
        "rmse": total_rmse,
        "count": int(err.size),
        "run_dir": info["run_dir"].name,
        "partial": bool(info.get("partial", False)),
        "predict_stride": int(info["predict_stride"]),
        "best_epoch": info.get("best_epoch", ""),
        **dist_by_h_mean,
    }
    return rows, dist_rows, overall


def write_csv(path, rows, fieldnames):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def fmt(value, digits=6):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return ""
    if not math.isfinite(value):
        return ""
    return f"{value:.{digits}f}"


def markdown_table(rows, columns, limit=None):
    rows = rows[:limit] if limit else rows
    lines = [
        "| " + " | ".join(label for label, _ in columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for row in rows:
        cells = []
        for _, key in columns:
            value = row.get(key, "")
            if isinstance(value, float):
                value = fmt(value)
            cells.append(str(value))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_report(path, root, infos, overall_rows, horizon_rows, distribution_rows, generated_files):
    complete = [info for info in infos if not info.get("partial")]
    partial = [info for info in infos if info.get("partial")]
    test_rows = sorted(
        [row for row in overall_rows if row["split"] == "test" and not row["partial"]],
        key=lambda row: row["mse"],
    )
    val_rows = sorted(
        [row for row in overall_rows if row["split"] == "val" and not row["partial"]],
        key=lambda row: row["mse"],
    )
    dist_test = sorted(
        [row for row in overall_rows if row["split"] == "test" and not row["partial"]],
        key=lambda row: row["mse"],
    )
    best_model = test_rows[0]["model"] if test_rows else ""
    best_h = [
        row for row in horizon_rows
        if row["split"] == "test" and row["model"] == best_model and not row["partial"]
    ]

    lines = [
        "# RadarJournal 2022 Sea State 5 Baselines - Normalized Best Model Summary",
        "",
        f"Output directory: `{root}`",
        "",
        "## Notes",
        "",
        "- Overall MSE/MAE/RMSE are normalized-space metrics from the validation-best checkpoint.",
        "- Per-horizon rows were recomputed from each saved best checkpoint for h=1..pred_len.",
        "- Distribution rows use normalized prediction/target curves per horizon; the report table averages those diagnostics over horizons.",
        "- This SCPNet-style folder uses `seq_len=32`, `pred_len=8`, `train_stride=100`, `predict_stride=100`, `clutter_only=1`, and `scaler_type=minmax`.",
        "- Incomplete runs, if any, are kept in CSV with `partial=True` only when `--include-partial` is used.",
        "",
        "## Complete Runs",
        "",
        markdown_table(
            [
                {
                    "model": info["model"],
                    "best_epoch": info.get("best_epoch", ""),
                    "predict_stride": info.get("predict_stride", ""),
                    "val_samples": info.get("val_samples", ""),
                    "test_samples": info.get("test_samples", ""),
                }
                for info in complete
            ],
            [
                ("model", "model"),
                ("best_epoch", "best_epoch"),
                ("predict_stride", "predict_stride"),
                ("val_samples", "val_samples"),
                ("test_samples", "test_samples"),
            ],
        ),
        "",
        "## Overall Ranking - Test",
        "",
        markdown_table(
            test_rows,
            [
                ("model", "model"),
                ("test_mse", "mse"),
                ("test_mae", "mae"),
                ("test_rmse", "rmse"),
                ("best_epoch", "best_epoch"),
            ],
        ),
        "",
        "## Overall Ranking - Val",
        "",
        markdown_table(
            val_rows,
            [
                ("model", "model"),
                ("val_mse", "mse"),
                ("val_mae", "mae"),
                ("val_rmse", "rmse"),
                ("best_epoch", "best_epoch"),
            ],
        ),
        "",
        f"## Per-Horizon Test Metrics - {best_model}",
        "",
        markdown_table(
            best_h,
            [
                ("h", "horizon"),
                ("mse", "mse"),
                ("mae", "mae"),
                ("rmse", "rmse"),
            ],
        ),
        "",
        "## Distribution Diagnostics - Test",
        "",
        markdown_table(
            dist_test,
            [
                ("model", "model"),
                ("pearson", "pearson"),
                ("peak_mae", "peak_mae"),
                ("spectral_mae_db", "spectral_mae_db"),
                ("acf_mae", "acf_mae"),
                ("skew_diff", "skew_diff"),
                ("kurt_diff", "kurt_diff"),
            ],
        ),
    ]

    if partial:
        lines.extend([
            "",
            "## Partial / Incomparable Runs",
            "",
            markdown_table(
                [
                    {
                        "model": info["model"],
                        "best_epoch": info.get("best_epoch", ""),
                        "predict_stride": info.get("predict_stride", ""),
                        "run_done": info.get("run_done", False),
                        "has_best_eval": info.get("has_best_eval", False),
                    }
                    for info in partial
                ],
                [
                    ("model", "model"),
                    ("best_epoch", "best_epoch"),
                    ("predict_stride", "predict_stride"),
                    ("run_done", "run_done"),
                    ("has_best_eval", "has_best_eval"),
                ],
            ),
        ])

    lines.extend([
        "",
        "## Generated Files",
        "",
    ])
    for file_path in generated_files:
        lines.append(f"- `{repo_path(file_path)}`")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    cli_args = parse_args()
    root = cli_args.outputs_root if cli_args.outputs_root.is_absolute() else PROJECT_ROOT / cli_args.outputs_root
    root = root.resolve()
    if not root.exists():
        raise FileNotFoundError(root)
    configured_run_args = load_configured_run_args(root)

    if cli_args.device == "cuda" and not torch.cuda.is_available():
        device = torch.device("cpu")
    else:
        device = torch.device("cuda:0" if cli_args.device == "cuda" else cli_args.device)

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    infos = [parse_run_dir(path) for path in sorted(root.iterdir()) if path.is_dir()]
    infos = [info for info in infos if info is not None]
    if not cli_args.include_partial:
        infos = [info for info in infos if not info.get("partial")]
    if not infos:
        raise RuntimeError(f"No run directories found under {root}")

    generated_dir = root / "best_model_summary"
    generated_dir.mkdir(parents=True, exist_ok=True)
    overall_csv = generated_dir / "best_model_overall_normalized.csv"
    horizon_csv = generated_dir / "best_model_horizon_normalized.csv"
    distribution_csv = generated_dir / "best_model_distribution_normalized.csv"
    config_json = generated_dir / "best_model_config_summary.json"
    report_md = generated_dir / "best_model_summary_normalized.md"

    if cli_args.skip_existing and overall_csv.exists() and horizon_csv.exists() and distribution_csv.exists():
        print(f"[Skip] existing summary files found in {generated_dir}", flush=True)
        return 0

    overall_rows = []
    horizon_rows = []
    distribution_rows = []
    config_runs = []
    loader_cache = {}

    for info in infos:
        if not info["checkpoint"].exists():
            raise FileNotFoundError(info["checkpoint"])
        print(
            f"[Eval] model={info['model']} partial={info['partial']} "
            f"ps={info['predict_stride']} checkpoint={repo_path(info['checkpoint'])}",
            flush=True,
        )
        args = build_eval_args(info, cli_args, configured_run_args.get(info["model"]))
        set_seed(args.seed)
        batch_size = int(cli_args.eval_batch_size or info.get("eval_batch_size", 128))
        val_loader, test_loader = cached_loaders(args, batch_size, int(cli_args.num_workers), loader_cache)

        model = load_model(args, info["checkpoint"], device)
        for split, loader in [("val", val_loader), ("test", test_loader)]:
            pred, true = collect_predictions(args, loader, model, device, info["model"], split)
            h_rows, d_rows, overall = metric_rows(info, split, pred, true)
            if info.get("has_best_eval"):
                overall[f"log_{split}_mse"] = float(info[f"{split}_mse"])
                overall[f"log_{split}_mae"] = float(info[f"{split}_mae"])
                overall[f"log_{split}_rmse"] = float(info[f"{split}_rmse"])
                overall[f"delta_{split}_mse"] = abs(overall["mse"] - overall[f"log_{split}_mse"])
                overall[f"delta_{split}_mae"] = abs(overall["mae"] - overall[f"log_{split}_mae"])
                overall[f"delta_{split}_rmse"] = abs(overall["rmse"] - overall[f"log_{split}_rmse"])
            horizon_rows.extend(h_rows)
            distribution_rows.extend(d_rows)
            overall_rows.append(overall)
            print(
                f"[Check] model={info['model']} split={split} mse={overall['mse']:.7f} "
                f"mae={overall['mae']:.7f} rmse={overall['rmse']:.7f}",
                flush=True,
            )

        config_runs.append({
            key: (str(value) if isinstance(value, Path) else value)
            for key, value in info.items()
            if key not in {"log_text"}
        })
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    overall_fields = [
        "model", "split", "mse", "mae", "rmse", "count",
        "smape", "pearson", "peak_mae", "peak_rmse", "spectral_mae_db",
        "acf_mae", "skew_diff", "kurt_diff",
        "best_epoch", "predict_stride", "partial", "run_dir",
        "log_val_mse", "log_val_mae", "log_val_rmse", "delta_val_mse", "delta_val_mae", "delta_val_rmse",
        "log_test_mse", "log_test_mae", "log_test_rmse", "delta_test_mse", "delta_test_mae", "delta_test_rmse",
    ]
    horizon_fields = [
        "model", "split", "horizon", "horizon_index", "mse", "mae", "rmse",
        "count", "best_epoch", "predict_stride", "partial", "run_dir",
    ]
    distribution_fields = [
        "model", "split", "horizon", "horizon_index", "mse", "mae", "rmse",
        "smape", "pearson", "peak_mae", "peak_rmse", "spectral_mae_db",
        "acf_mae", "skew_true", "skew_pred", "skew_diff",
        "kurt_true", "kurt_pred", "kurt_diff", "num_points",
        "count", "best_epoch", "predict_stride", "partial", "run_dir",
    ]

    write_csv(overall_csv, overall_rows, overall_fields)
    write_csv(horizon_csv, horizon_rows, horizon_fields)
    write_csv(distribution_csv, distribution_rows, distribution_fields)

    config_payload = {
        "source_output_dir": str(root),
        "generated_dir": str(generated_dir),
        "device": str(device),
        "loader_kwargs": LOADER_KWARGS,
        "notes": [
            "Metrics are normalized unless a column explicitly says inverse/original.",
            "Complete comparable baseline rows have partial=false.",
            "This run group uses SCPNet-style seq_len=32, pred_len=8, train_stride=100, predict_stride=100, clutter_only=1, scaler_type=minmax.",
            "Per-run logs and baselines_config.json are used as source of truth for model/config reconstruction.",
        ],
        "runs": config_runs,
    }
    config_json.write_text(json.dumps(config_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    generated_files = [overall_csv, horizon_csv, distribution_csv, config_json, report_md]
    write_report(report_md, root, infos, overall_rows, horizon_rows, distribution_rows, generated_files)
    print(f"[Done] wrote summary to {repo_path(generated_dir)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

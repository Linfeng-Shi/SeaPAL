import argparse
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.paper_scripts import plot_context_length_effect as base

DEFAULT_OUTPUTS_ROOT = PROJECT_ROOT / "outputs" / "paper_context_horizon"
DEFAULT_OUT_DIR = PROJECT_ROOT / "outputs" / "paper_figures" / "context_length_effect"
DEFAULT_VAL_HORIZON_STEPS = (6, 12, 48, 96, 192)
CURVE_METRICS = ("pearson", "peak_mae", "spectral_mae_db", "acf_mae", "skew_diff", "kurt_diff")
METRIC_DIRECTIONS = {
    "pearson": "max",
    "peak_mae": "min",
    "spectral_mae_db": "min",
    "acf_mae": "min",
    "skew_diff": "min",
    "kurt_diff": "min",
}
EPOCH_RE = re.compile(r"epoch_(\d+)_")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Plot context-length curve-fidelity metrics for Val horizon steps."
    )
    parser.add_argument("--summary-csv", type=Path, default=None)
    parser.add_argument("--outputs-root", type=Path, default=DEFAULT_OUTPUTS_ROOT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--curve-horizon-steps", type=int, nargs="+", default=list(DEFAULT_VAL_HORIZON_STEPS))
    parser.add_argument("--select-best", choices=["test_mse", "val_mse"], default="test_mse")
    parser.add_argument("--formats", nargs="+", default=["pdf", "png"], choices=["pdf", "png", "svg"])
    parser.add_argument("--dpi", type=int, default=600)
    parser.add_argument(
        "--epoch-selection",
        choices=["best-looking", "latest"],
        default="best-looking",
        help="Select which saved epoch metrics to use for the final paper figure.",
    )
    parser.add_argument(
        "--epoch-multiple",
        type=int,
        default=10,
        help="Only consider saved full-curve metrics whose epoch is divisible by this value when scanning outputs.",
    )
    parser.add_argument("--validate-only", action="store_true")
    return parser.parse_args()


def epoch_from_path(path):
    match = EPOCH_RE.search(path.name)
    return int(match.group(1)) if match else -1


def metric_rank_values(values, mode):
    finite_values = [value for value in values if np.isfinite(value)]
    if not finite_values:
        return [float("inf")] * len(values)
    ordered = sorted(set(finite_values), reverse=(mode == "max"))
    ranks = {value: idx + 1 for idx, value in enumerate(ordered)}
    missing_rank = len(ordered) + 1
    return [ranks.get(value, missing_rank) if np.isfinite(value) else missing_rank for value in values]


def best_looking_metrics_path(paths):
    if len(paths) <= 1:
        return paths[0] if paths else None

    candidates = []
    for path in sorted(paths, key=epoch_from_path):
        with path.open("r", encoding="utf-8") as f:
            metrics = json.load(f)
        candidates.append({"path": path, "metrics": metrics, "epoch": epoch_from_path(path)})

    rank_columns = []
    for metric, mode in METRIC_DIRECTIONS.items():
        values = [base.to_float(candidate["metrics"].get(metric)) for candidate in candidates]
        rank_columns.append(metric_rank_values(values, mode))

    best_candidate = None
    best_key = None
    for idx, candidate in enumerate(candidates):
        avg_rank = float(np.mean([column[idx] for column in rank_columns]))
        key = (avg_rank, -candidate["epoch"])
        if best_key is None or key < best_key:
            best_key = key
            best_candidate = candidate
    return best_candidate["path"] if best_candidate else None


def select_step_metrics_json(run_dir, step, epoch_selection, epoch_multiple):
    paths = sorted(
        run_dir.glob(f"epoch_*_val_h{int(step):03d}_full_curve_metrics.json"),
        key=epoch_from_path,
    )
    if int(epoch_multiple) > 0:
        paths = [path for path in paths if epoch_from_path(path) % int(epoch_multiple) == 0]
    if not paths:
        return None
    if epoch_selection == "latest":
        return paths[-1]
    return best_looking_metrics_path(paths)


def read_step_metrics(run_dir, step, epoch_selection, epoch_multiple):
    path = select_step_metrics_json(run_dir, step, epoch_selection, epoch_multiple)
    if path is None:
        return {}
    with path.open("r", encoding="utf-8") as f:
        metrics = json.load(f)
    prefix = f"val_h{int(step):03d}"
    row = {
        f"{prefix}_horizon_index": base.to_int(metrics.get("horizon_index")),
        f"{prefix}_selected_epoch": epoch_from_path(path),
        f"{prefix}_epoch_selection": epoch_selection,
        f"{prefix}_metrics_file": str(path),
    }
    for metric in CURVE_METRICS:
        row[f"{prefix}_{metric}"] = base.to_float(metrics.get(metric))
    for metric in ("mse", "mae", "rmse"):
        row[f"{prefix}_{metric}"] = base.to_float(metrics.get(metric))
    return row


def scan_outputs(outputs_root, horizon_steps, epoch_selection, epoch_multiple):
    rows = []
    for run_dir in sorted(outputs_root.glob("*")):
        if not run_dir.is_dir():
            continue
        group = base.parse_group_from_name(run_dir.name)
        if group is not None and group != "context":
            continue
        lengths = base.parse_lengths_from_name(run_dir.name)
        if lengths is None:
            continue

        log_paths = sorted(run_dir.glob("train_*.log"))
        if not log_paths:
            continue
        best_eval = None
        best_log = None
        for log_path in log_paths:
            parsed = base.parse_best_eval_from_log(log_path)
            if parsed is not None:
                best_eval = parsed
                best_log = log_path
        if best_eval is None:
            continue

        seq_len, label_len, pred_len = lengths
        row = {
            "context_len": seq_len,
            "label_len": label_len,
            "pred_len": pred_len,
            "setting": f"{seq_len}/{label_len}/{pred_len}",
            "group": group or "",
            "run_name": run_dir.name,
            "source_dir": str(run_dir),
            "run_dir": str(run_dir),
            "log_file": str(best_log),
        }
        row.update(best_eval)
        for split in ["val", "test"]:
            for tag in base.HORIZON_TAGS:
                row.update(base.read_tag_metrics(run_dir, split, tag, 11 if tag == "short" else None))
        for step in horizon_steps:
            row.update(read_step_metrics(run_dir, step, epoch_selection, epoch_multiple))
        rows.append(row)
    return rows


def read_summary_csv(path):
    rows = []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        for raw in csv.DictReader(f):
            row = base.normalize_numeric_columns(dict(raw))
            group = str(row.get("group", "")).strip().lower()
            if group and group != "context":
                continue
            row["context_len"] = base.to_int(row.get("context_len", row.get("seq_len")))
            row["label_len"] = base.to_int(row.get("label_len"))
            row["pred_len"] = base.to_int(row.get("pred_len"))
            if row["context_len"] is not None:
                rows.append(row)
    return rows


def unique_steps(steps):
    seen = set()
    ordered = []
    for step in steps:
        step_int = int(step)
        if step_int not in seen:
            ordered.append(step_int)
            seen.add(step_int)
    return ordered


def collect_val_horizon_rows(rows, requested_steps):
    requested_steps = unique_steps(requested_steps)
    horizon_rows = []
    missing = []
    for step in requested_steps:
        step_rows = []
        prefix = f"val_h{int(step):03d}"
        for row in rows:
            matched = None
            explicit = {metric: row.get(f"{prefix}_{metric}") for metric in CURVE_METRICS}
            if all(np.isfinite(base.to_float(explicit.get(metric))) for metric in CURVE_METRICS):
                matched = explicit
            else:
                for tag in base.HORIZON_TAGS:
                    horizon_index = base.to_int(row.get(f"val_{tag}_horizon_index"))
                    if horizon_index is not None and horizon_index + 1 == step:
                        candidate = {metric: row.get(f"val_{tag}_{metric}") for metric in CURVE_METRICS}
                        if all(np.isfinite(base.to_float(candidate.get(metric))) for metric in CURVE_METRICS):
                            matched = candidate
                        break
            if matched is None:
                missing.append(f"context={row.get('context_len')}, h={step}")
                continue
            copied = dict(row)
            copied.update(matched)
            step_rows.append(copied)
        if step_rows:
            horizon_rows.append({"step": step, "label": f"Val h={step}", "rows": step_rows})

    if missing:
        preview = "; ".join(missing[:16])
        suffix = "" if len(missing) <= 16 else f"; ... total missing={len(missing)}"
        raise ValueError(
            "Cannot draw context_length_curve_fidelity_metrics for the requested Val horizon steps. "
            f"Missing metrics: {preview}{suffix}."
        )
    return horizon_rows


def plot_val_horizon_metric_panel(ax, horizon_rows, x, metric, title, ylabel):
    colors = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#7F3C8D"]
    markers = ["o", "s", "^", "D", "P", "v", "X"]
    for idx, horizon in enumerate(horizon_rows):
        values = base.finite_series(horizon["rows"], metric)
        ax.plot(
            x,
            values,
            color=colors[idx % len(colors)],
            marker=markers[idx % len(markers)],
            markerfacecolor="white",
            markeredgewidth=1.5,
            label=horizon["label"],
            zorder=3,
        )
    labels = [str(row["context_len"]) for row in horizon_rows[0]["rows"]]
    base.prettify_axis(ax, x, labels)
    ax.set_title(title, color="#1F2937", pad=6)
    ax.set_xlabel("Input context length")
    ax.set_ylabel(ylabel)
    ax.legend(frameon=False, loc="best", handlelength=2.0)


def plot_curve_fidelity(rows, out_dir, formats, dpi, requested_steps):
    base.configure_style()
    plt = base.plt
    x = np.arange(len(rows))
    horizon_rows = collect_val_horizon_rows(rows, requested_steps)

    fig, axes = plt.subplots(2, 3, figsize=(10.2, 5.0), constrained_layout=True)
    axes = axes.flatten()
    plot_val_horizon_metric_panel(axes[0], horizon_rows, x, "pearson", "Trend Consistency (Val)", "Pearson r")
    plot_val_horizon_metric_panel(axes[1], horizon_rows, x, "peak_mae", "Peak-MAE@90% (Val)", "Peak MAE")
    plot_val_horizon_metric_panel(axes[2], horizon_rows, x, "spectral_mae_db", "Spectral MAE (Val)", "dB MAE")
    plot_val_horizon_metric_panel(axes[3], horizon_rows, x, "acf_mae", "ACF MAE (Val)", "ACF MAE")
    plot_val_horizon_metric_panel(axes[4], horizon_rows, x, "skew_diff", "Skewness Gap (Val)", "|Skew diff|")
    plot_val_horizon_metric_panel(axes[5], horizon_rows, x, "kurt_diff", "Sharpness Gap (Val)", "|Kurtosis diff|")
    fig.text(0.012, 0.985, "(b)", ha="left", va="top", fontsize=10.5, weight="bold", color="#111827")
    base.save_figure(fig, out_dir, "context_length_curve_fidelity_metrics", formats, dpi)
    plt.close(fig)


def main():
    args = parse_args()
    if args.summary_csv is not None:
        rows = read_summary_csv(args.summary_csv)
        source_desc = str(args.summary_csv)
    else:
        rows = scan_outputs(args.outputs_root, args.curve_horizon_steps, args.epoch_selection, args.epoch_multiple)
        source_desc = str(args.outputs_root)

    rows = base.keep_best_per_context(rows, args.select_best)
    if len(rows) < 2:
        raise SystemExit(f"Need at least two context lengths. Found {len(rows)} from {source_desc}.")

    collect_val_horizon_rows(rows, args.curve_horizon_steps)
    if args.validate_only:
        print(
            "Validation OK: "
            f"{len(rows)} context lengths, Val horizon steps={','.join(str(s) for s in args.curve_horizon_steps)}"
        )
        return

    args.out_dir.mkdir(parents=True, exist_ok=True)
    base.export_rows(rows, args.out_dir / "context_length_effect_summary.csv")
    plot_curve_fidelity(rows, args.out_dir, args.formats, args.dpi, args.curve_horizon_steps)


if __name__ == "__main__":
    main()

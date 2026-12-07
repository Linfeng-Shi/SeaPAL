"""Task-specific V20 hyperparameter tuning without changing the model method."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Iterable, Mapping


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PYTHON_EXE = Path(r"D:\shilinfeng\miniconda3\envs\torch22\python.exe")
DATA_ROOT = PROJECT_ROOT / "dataset" / "sea_clutter"
LLM_PATH = PROJECT_ROOT / "hf" / "gpt2"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "method" / "V20" / "tuning" / "radar_journal_tasks_20260727"

SINGLE_FILE = (
    "radar_journal_all_sea_states/sea_state5/20221112180016_stare_HH/"
    "radar_journal_2022_20221112180016_HH_T1_seaclutter.csv"
)
ALL_STATES = "radar_journal_all_sea_states"
RANGE_BINS = "150,200,250,300,350,400,500,550,650,700,750"

FIXED_ARGS = [
    "--seq-len", "64",
    "--label-len", "64",
    "--pred-len", "512",
    "--train-stride", "10",
    "--predict-stride", "10",
    "--radar-journal-sequence-mode", "range_bin",
    "--radar-journal-split-context", "independent",
    "--radar-journal-roll-window", "16",
    "--radar-journal-lag-list", "1,2,3,5,10,20",
    "--radar-journal-split-seed", "2026",
    "--d-model", "160",
    "--patch-len", "8",
    "--patch-stride", "8",
    "--forecast-basis-dim", "6",
    "--reprogramming-rank", "160",
    "--group-balance-weight", "0.50",
    "--coefficient-loss-weight", "0.05",
    "--adapter-regularization-weight", "0.0001",
    "--llm-layers", "12",
    "--batch-size", "64",
    "--eval-batch-size", "64",
    "--gradient-clip", "1.0",
    "--cosine-t-max", "30",
    "--cosine-eta-min", "0.00005",
    "--early-stop-warmup-epochs", "20",
    "--early-stop-patience", "10",
    "--early-stop-min-delta", "0.000001",
    "--num-workers", "0",
    "--seed", "2026",
    "--log-interval", "100",
]

BASE = {
    "learning_rate": 1e-3,
    "weight_decay": 0.0,
    "dropout": 0.10,
    "metadata_dropout": 0.50,
    "ema_decay": 0.9995,
    "ema_warmup_steps": 200,
    "output_shrinkage": 0.43,
}

PROFILES = {
    "task1": {
        "baseline": BASE,
        "lower_lr": {**BASE, "learning_rate": 5e-4},
        "domain_regularization": {**BASE, "weight_decay": 1e-5, "dropout": 0.20, "metadata_dropout": 0.85},
        "response_ema": {**BASE, "ema_decay": 0.9990, "ema_warmup_steps": 100, "output_shrinkage": 0.33},
        "balanced": {
            **BASE,
            "learning_rate": 5e-4,
            "weight_decay": 1e-5,
            "dropout": 0.18,
            "metadata_dropout": 0.85,
            "ema_decay": 0.9990,
            "ema_warmup_steps": 100,
            "output_shrinkage": 0.35,
        },
    },
    "task2": {
        "baseline": BASE,
        "lower_lr": {**BASE, "learning_rate": 5e-4},
        "domain_regularization": {**BASE, "weight_decay": 5e-5, "dropout": 0.25, "metadata_dropout": 1.00},
        "response_ema": {**BASE, "ema_decay": 0.9985, "ema_warmup_steps": 100, "output_shrinkage": 0.31},
        "balanced": {
            **BASE,
            "learning_rate": 5e-4,
            "weight_decay": 5e-5,
            "dropout": 0.20,
            "metadata_dropout": 1.00,
            "ema_decay": 0.9990,
            "ema_warmup_steps": 100,
            "output_shrinkage": 0.33,
        },
    },
    "task4": {
        "baseline": BASE,
        "lower_lr": {**BASE, "learning_rate": 3e-4},
        "few_shot_regularization": {**BASE, "weight_decay": 1e-4, "dropout": 0.30, "metadata_dropout": 0.80},
        "response_ema": {**BASE, "ema_decay": 0.9950, "ema_warmup_steps": 50, "output_shrinkage": 0.33},
        "balanced": {
            **BASE,
            "learning_rate": 3e-4,
            "weight_decay": 1e-4,
            "dropout": 0.25,
            "metadata_dropout": 0.80,
            "ema_decay": 0.9950,
            "ema_warmup_steps": 50,
            "output_shrinkage": 0.35,
        },
    },
    "task5": {
        "baseline": BASE,
        "lower_lr": {**BASE, "learning_rate": 5e-4},
        "in_domain_regularization": {**BASE, "weight_decay": 1e-5, "dropout": 0.15, "metadata_dropout": 0.25},
        "response_ema": {**BASE, "ema_decay": 0.9990, "ema_warmup_steps": 100, "output_shrinkage": 0.35},
        "balanced": {
            **BASE,
            "learning_rate": 5e-4,
            "weight_decay": 1e-5,
            "dropout": 0.12,
            "metadata_dropout": 0.25,
            "ema_decay": 0.9990,
            "ema_warmup_steps": 100,
            "output_shrinkage": 0.37,
        },
    },
}


def settings() -> list[dict[str, object]]:
    result: list[dict[str, object]] = [
        {
            "task": "task1",
            "name": "task1_cross_range_bin",
            "args": [
                "--data-path", SINGLE_FILE,
                "--radar-journal-train-ratio", "0.6",
                "--radar-journal-val-ratio", "0.1",
                "--radar-journal-split-mode", "range_bin",
                "--radar-journal-recursive-data", "0",
            ],
        },
        {
            "task": "task2",
            "name": "task2_train_ss4_test_ss5",
            "args": [
                "--data-path", ALL_STATES,
                "--train-sea-state", "4",
                "--test-sea-states", "5",
                "--radar-journal-train-ratio", "0.9",
                "--radar-journal-val-ratio", "0.1",
                "--radar-journal-split-mode", "time",
                "--radar-journal-range-bins", RANGE_BINS,
                "--radar-journal-recursive-data", "1",
            ],
        },
        {
            "task": "task2",
            "name": "task2_train_ss5_test_ss4",
            "args": [
                "--data-path", ALL_STATES,
                "--train-sea-state", "5",
                "--test-sea-states", "4",
                "--radar-journal-train-ratio", "0.9",
                "--radar-journal-val-ratio", "0.1",
                "--radar-journal-split-mode", "time",
                "--radar-journal-range-bins", RANGE_BINS,
                "--radar-journal-recursive-data", "1",
            ],
        },
    ]
    for sea_states, suffix in (("4", "ss4"), ("5", "ss5"), ("4,5", "ss4_ss5")):
        result.append(
            {
                "task": "task4",
                "name": f"task4_{suffix}",
                "args": [
                    "--data-path", ALL_STATES,
                    "--sea-states", sea_states,
                    "--radar-journal-train-ratio", "0.2",
                    "--radar-journal-val-ratio", "0.2",
                    "--radar-journal-split-mode", "time",
                    "--radar-journal-range-bins", RANGE_BINS,
                    "--radar-journal-recursive-data", "1",
                ],
            }
        )
    result.append(
        {
            "task": "task5",
            "name": "task5_original_time_split",
            "args": [
                "--data-path", SINGLE_FILE,
                "--radar-journal-train-ratio", "0.6",
                "--radar-journal-val-ratio", "0.1",
                "--radar-journal-split-mode", "time",
                "--radar-journal-recursive-data", "0",
            ],
        }
    )
    return result


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--tasks", default="task1,task2,task4,task5")
    result.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    result.add_argument("--device", default="cuda")
    result.add_argument("--wait-pid", type=int, default=0)
    result.add_argument("--screen-epochs", type=int, default=12)
    result.add_argument("--screen-train-batches", type=int, default=512)
    result.add_argument("--full-finalists", type=int, default=2)
    result.add_argument("--dry-run", action="store_true")
    return result


def _pid_exists(pid: int) -> bool:
    if pid <= 0:
        return False
    completed = subprocess.run(
        [
            "powershell", "-NoProfile", "-Command",
            f"if (Get-Process -Id {pid} -ErrorAction SilentlyContinue) {{ exit 0 }} else {{ exit 1 }}",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return completed.returncode == 0


def _wait_for_pid(pid: int) -> None:
    if pid <= 0:
        return
    print(f"[wait] current V20 training pid={pid}", flush=True)
    while _pid_exists(pid):
        time.sleep(30)
    print(f"[wait_done] pid={pid}", flush=True)


def _profile_args(profile: Mapping[str, float]) -> list[str]:
    return [
        "--learning-rate", str(profile["learning_rate"]),
        "--weight-decay", str(profile["weight_decay"]),
        "--dropout", str(profile["dropout"]),
        "--metadata-dropout", str(profile["metadata_dropout"]),
        "--ema-decay", str(profile["ema_decay"]),
        "--ema-warmup-steps", str(int(profile["ema_warmup_steps"])),
        "--output-shrinkage", str(profile["output_shrinkage"]),
    ]


def _command(
    setting: Mapping[str, object],
    profile: Mapping[str, float],
    run_name: str,
    output_root: Path,
    device: str,
    epochs: int,
    max_train_batches: int,
    skip_test: bool,
    evaluate_checkpoint: Path | None = None,
) -> list[str]:
    python_exe = str(PYTHON_EXE if PYTHON_EXE.exists() else Path(sys.executable))
    command = [
        python_exe, "-u", "-m", "method.V20.run_experiment",
        "--task", str(setting["task"]),
        "--run-name", run_name,
        "--root-path", str(DATA_ROOT),
        "--output-root", str(output_root),
        *FIXED_ARGS,
        *[str(value) for value in setting["args"]],
        *(_profile_args(profile)),
        "--epochs", str(epochs),
        "--max-train-batches", str(max_train_batches),
        "--max-eval-batches", "0",
        "--llm-path", str(LLM_PATH),
        "--disable-speckle",
        "--device", device,
        "--tuning-mode",
    ]
    if skip_test:
        command.append("--skip-test")
    if evaluate_checkpoint is not None:
        command.extend(["--evaluate-checkpoint", str(evaluate_checkpoint)])
    return command


def _run(command: Iterable[str], log_path: Path, dry_run: bool) -> None:
    command = [str(value) for value in command]
    print("[command] " + " ".join(command), flush=True)
    if dry_run:
        return
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env.setdefault("PYTHONWARNINGS", "ignore")
    with log_path.open("a", encoding="utf-8") as handle:
        completed = subprocess.run(
            command,
            cwd=PROJECT_ROOT,
            env=env,
            stdout=handle,
            stderr=subprocess.STDOUT,
        )
    if completed.returncode != 0:
        raise RuntimeError(f"tuning command failed ({completed.returncode}); see {log_path}")


def _train_candidate(
    setting: Mapping[str, object],
    profile_name: str,
    profile: Mapping[str, float],
    stage: str,
    output_root: Path,
    options: argparse.Namespace,
) -> tuple[Path, dict[str, object]]:
    screen = stage == "screen"
    run_name = f"{setting['name']}__{stage}__{profile_name}"
    run_dir = output_root / run_name
    result_path = run_dir / "tuning_result.json"
    if not result_path.exists():
        command = _command(
            setting,
            profile,
            run_name,
            output_root,
            options.device,
            options.screen_epochs if screen else 100,
            options.screen_train_batches if screen else 0,
            True,
        )
        last_path = run_dir / "checkpoints" / "last.pt"
        if run_dir.exists() and last_path.exists():
            command.append("--resume")
        _run(command, output_root / "logs" / f"{run_name}.log", options.dry_run)
    if options.dry_run:
        return run_dir, {}
    result = json.loads(result_path.read_text(encoding="utf-8"))
    return run_dir, result


def _validation_mse(result: Mapping[str, object]) -> float:
    validation = result.get("validation_full") or result["selection_validation"]
    return float(validation["normalized_mse"])


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")


def main() -> int:
    options = parser().parse_args()
    output_root = options.output_root if options.output_root.is_absolute() else PROJECT_ROOT / options.output_root
    selected_tasks = {item.strip() for item in options.tasks.split(",") if item.strip()}
    unknown = selected_tasks - set(PROFILES)
    if unknown:
        raise ValueError(f"unknown tasks: {sorted(unknown)}")
    if not 1 <= options.full_finalists <= 5:
        raise ValueError("full_finalists must be in [1, 5]")
    output_root.mkdir(parents=True, exist_ok=True)
    manifest = {
        "method_contract": "V20 model, inputs, frozen LLM, loss, query decoder, and six-mode basis unchanged",
        "fixed_protocol": FIXED_ARGS,
        "screen": {
            "epochs": options.screen_epochs,
            "max_train_batches_per_epoch": options.screen_train_batches,
            "validation": "full validation split",
            "test": "not loaded",
        },
        "full_stage": {
            "epochs": 100,
            "finalists_per_setting": options.full_finalists,
            "selection": "validation normalized MSE",
            "test": "evaluated once for the selected full-budget checkpoint",
        },
        "profiles": PROFILES,
        "settings": [setting for setting in settings() if setting["task"] in selected_tasks],
    }
    _write_json(output_root / "tuning_manifest.json", manifest)
    _wait_for_pid(options.wait_pid)

    summary: list[dict[str, object]] = []
    for setting in settings():
        task = str(setting["task"])
        if task not in selected_tasks:
            continue
        screen_rows = []
        for profile_name, profile in PROFILES[task].items():
            run_dir, result = _train_candidate(
                setting, profile_name, profile, "screen", output_root, options
            )
            if options.dry_run:
                continue
            screen_rows.append(
                {
                    "profile": profile_name,
                    "validation_mse": _validation_mse(result),
                    "selected_epoch": result["selected_epoch"],
                    "run_dir": str(run_dir),
                }
            )
        if options.dry_run:
            continue
        screen_rows.sort(key=lambda row: row["validation_mse"])
        finalists = screen_rows[: options.full_finalists]
        full_rows = []
        for finalist in finalists:
            profile_name = str(finalist["profile"])
            run_dir, result = _train_candidate(
                setting, profile_name, PROFILES[task][profile_name], "full", output_root, options
            )
            full_rows.append(
                {
                    "profile": profile_name,
                    "validation_mse": _validation_mse(result),
                    "selected_epoch": result["selected_epoch"],
                    "run_dir": str(run_dir),
                }
            )
        full_rows.sort(key=lambda row: row["validation_mse"])
        winner = full_rows[0]
        winner_profile = str(winner["profile"])
        winner_dir = Path(str(winner["run_dir"]))
        checkpoint = winner_dir / "checkpoints" / "best_mse.pt"
        final_path = winner_dir / "final_results.json"
        if not final_path.exists():
            command = _command(
                setting,
                PROFILES[task][winner_profile],
                winner_dir.name,
                output_root,
                options.device,
                100,
                0,
                False,
                evaluate_checkpoint=checkpoint,
            )
            _run(command, output_root / "logs" / f"{winner_dir.name}__test.log", options.dry_run)
        final_result = json.loads(final_path.read_text(encoding="utf-8"))
        row = {
            "task": task,
            "setting": setting["name"],
            "screen_ranking": screen_rows,
            "full_ranking": full_rows,
            "selected_profile": winner_profile,
            "selected_hyperparameters": PROFILES[task][winner_profile],
            "validation_mse": final_result["validation_full"]["normalized_mse"],
            "test": final_result["test"],
            "external_test": final_result["external_test"],
        }
        summary.append(row)
        _write_json(output_root / "tuning_summary.json", summary)
        print(
            f"[setting_done] {setting['name']} profile={winner_profile} "
            f"val={row['validation_mse']:.8f}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

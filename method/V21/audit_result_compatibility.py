from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch


EXPECTED_TOTAL_PARAMETERS = 124_657_366
EXPECTED_TRAINABLE_PARAMETERS = 217_558
EXPECTED_FORECAST_HEAD_SHAPE = (6, 640)
LEGACY_TOTAL_PARAMETERS = 124_654_646
LEGACY_TRAINABLE_PARAMETERS = 214_838
LEGACY_FORECAST_HEAD_SHAPE = (6, 160)
EXPECTED_SPLITS = {
    "cross_range_bin": (0.6, 0.1, 0.3),
    "few_shot_sea_states": (0.2, 0.2, 0.6),
    "chronological_64_step": (0.6, 0.1, 0.3),
}


def _ratios(configuration: dict[str, object]) -> tuple[float, float, float] | None:
    task = configuration.get("task", {})
    if not isinstance(task, dict):
        return None
    values = task.get("ratios")
    if not isinstance(values, list) or len(values) != 3:
        return None
    return tuple(float(value) for value in values)


def audit_run(run_dir: Path) -> list[str]:
    issues: list[str] = []
    configuration_path = run_dir / "configuration.json"
    checkpoint_path = run_dir / "checkpoints" / "best_mse.pt"
    if not configuration_path.exists():
        return ["missing configuration.json"]
    if not checkpoint_path.exists():
        return ["missing checkpoints/best_mse.pt"]

    configuration = json.loads(configuration_path.read_text(encoding="utf-8"))
    counts = configuration.get("parameter_counts", {})
    if not isinstance(counts, dict):
        issues.append("missing parameter_counts")
    else:
        if int(counts.get("total", -1)) != EXPECTED_TOTAL_PARAMETERS:
            issues.append(f"total parameters={counts.get('total')} (expected {EXPECTED_TOTAL_PARAMETERS})")
        if int(counts.get("trainable", -1)) != EXPECTED_TRAINABLE_PARAMETERS:
            issues.append(
                f"trainable parameters={counts.get('trainable')} (expected {EXPECTED_TRAINABLE_PARAMETERS})"
            )

    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = payload.get("model", {})
    if "llm.query_gate.weight" in state:
        issues.append("checkpoint contains legacy llm.query_gate.weight")
    head = state.get("forecast_head.weight")
    if head is None:
        issues.append("checkpoint lacks forecast_head.weight")
    elif tuple(head.shape) != EXPECTED_FORECAST_HEAD_SHAPE:
        issues.append(
            f"forecast_head.weight shape={tuple(head.shape)} (expected {EXPECTED_FORECAST_HEAD_SHAPE})"
        )

    task = configuration.get("task", {})
    task_name = task.get("name") if isinstance(task, dict) else None
    expected = EXPECTED_SPLITS.get(str(task_name))
    actual = _ratios(configuration)
    if expected is not None and actual != expected:
        issues.append(f"split ratios={actual} (expected {expected})")
    if task_name == "cross_sea_state":
        provider = task.get("provider_args", {}) if isinstance(task, dict) else {}
        train_ratio = float(provider.get("radar_journal_train_ratio", -1.0))
        val_ratio = float(provider.get("radar_journal_val_ratio", -1.0))
        if (train_ratio, val_ratio) != (0.9, 0.1):
            issues.append(
                f"source sea-state train/validation ratios={(train_ratio, val_ratio)} (expected (0.9, 0.1))"
            )
        data = configuration.get("data", {})
        if isinstance(data, dict) and int(data.get("validation_samples", -1)) == int(data.get("test_samples", -2)):
            issues.append("cross-sea-state validation and external test have identical sample counts")
    return issues


def audit_legacy_gated_run(run_dir: Path) -> list[str]:
    """Validate the archived gated-query V21 checkpoints without treating them as final SeaPAL."""
    issues: list[str] = []
    configuration_path = run_dir / "configuration.json"
    checkpoint_path = run_dir / "checkpoints" / "best_mse.pt"
    if not configuration_path.exists():
        return ["missing configuration.json"]
    if not checkpoint_path.exists():
        return ["missing checkpoints/best_mse.pt"]

    configuration = json.loads(configuration_path.read_text(encoding="utf-8"))
    counts = configuration.get("parameter_counts", {})
    if int(counts.get("total", -1)) != LEGACY_TOTAL_PARAMETERS:
        issues.append(f"total parameters={counts.get('total')} (expected {LEGACY_TOTAL_PARAMETERS})")
    if int(counts.get("trainable", -1)) != LEGACY_TRAINABLE_PARAMETERS:
        issues.append(
            f"trainable parameters={counts.get('trainable')} (expected {LEGACY_TRAINABLE_PARAMETERS})"
        )

    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = payload.get("model", {})
    gate = state.get("llm.query_gate.weight")
    if gate is None or tuple(gate.shape) != (1, 160):
        issues.append(f"llm.query_gate.weight shape={None if gate is None else tuple(gate.shape)}")
    head = state.get("forecast_head.weight")
    if head is None or tuple(head.shape) != LEGACY_FORECAST_HEAD_SHAPE:
        issues.append(
            f"forecast_head.weight shape={None if head is None else tuple(head.shape)} "
            f"(expected {LEGACY_FORECAST_HEAD_SHAPE})"
        )
    return issues


def main() -> int:
    parser = argparse.ArgumentParser(description="Reject V21 outputs incompatible with the final direct-query method.")
    parser.add_argument("output_root", type=Path)
    args = parser.parse_args()
    run_dirs = sorted(path for path in args.output_root.iterdir() if (path / "configuration.json").exists())
    if not run_dirs:
        raise FileNotFoundError(f"No V21 run directories found under {args.output_root}")

    failed = False
    for run_dir in run_dirs:
        issues = audit_run(run_dir)
        if issues:
            failed = True
            print(f"FAIL {run_dir.name}")
            for issue in issues:
                print(f"  - {issue}")
        else:
            print(f"PASS {run_dir.name}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

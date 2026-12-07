from __future__ import annotations

import argparse
import json
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import torch

from .config import project_root
from .data import adapted_loader
from .experiments import build_experiment
from .model import SeaClutterV21
from .run_experiment import configs_from_args, parser as experiment_parser
from .trainer import evaluate_basic, fit_target_forecast_mean


def _write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


@contextmanager
def _unchanged() -> Iterator[None]:
    yield


@contextmanager
def _zero_parameter(parameter: torch.Tensor) -> Iterator[None]:
    original = parameter.detach().clone()
    try:
        with torch.no_grad():
            parameter.zero_()
        yield
    finally:
        with torch.no_grad():
            parameter.copy_(original)


@contextmanager
def _collapse_query_roles(model: SeaClutterV21) -> Iterator[None]:
    forecast_query = model.llm.forecast_query.detach().clone()
    role_embedding = model.llm.query_role_embedding.detach().clone()
    try:
        with torch.no_grad():
            model.llm.forecast_query.copy_(model.llm.forecast_query.mean(dim=1, keepdim=True))
            model.llm.query_role_embedding.copy_(
                model.llm.query_role_embedding.mean(dim=0, keepdim=True)
            )
        yield
    finally:
        with torch.no_grad():
            model.llm.forecast_query.copy_(forecast_query)
            model.llm.query_role_embedding.copy_(role_embedding)


@contextmanager
def _neutral_anchor_dynamics(model: SeaClutterV21) -> Iterator[None]:
    def neutralize(_module, inputs):
        return (torch.zeros_like(inputs[0]),)

    handle = model.llm.global_family_projection[4].register_forward_pre_hook(neutralize)
    try:
        yield
    finally:
        handle.remove()


@contextmanager
def _zero_forecast_mode(model: SeaClutterV21, mode: int) -> Iterator[None]:
    weight = model.forecast_head.weight[mode].detach().clone()
    bias = model.forecast_head.bias[mode].detach().clone()
    try:
        with torch.no_grad():
            model.forecast_head.weight[mode].zero_()
            model.forecast_head.bias[mode].zero_()
        yield
    finally:
        with torch.no_grad():
            model.forecast_head.weight[mode].copy_(weight)
            model.forecast_head.bias[mode].copy_(bias)


@torch.no_grad()
def _predictability_audit(model, loader, device) -> dict[str, float]:
    totals = {
        "model_sse": 0.0,
        "history_mean_sse": 0.0,
        "oracle_window_mean_sse": 0.0,
        "oracle_window_linear_sse": 0.0,
        "model_window_mean_only_sse": 0.0,
        "model_mean_to_target_mean_sse": 0.0,
        "target_within_window_sse": 0.0,
    }
    point_count = 0
    window_count = 0
    time = torch.linspace(-1.0, 1.0, model.config.pred_len, device=device)
    time = time - time.mean()
    time_energy = time.square().sum()
    model_means = []
    target_means = []
    model.eval()
    for cpu_batch in loader:
        batch = {name: value.to(device) for name, value in cpu_batch.items()}
        prediction = model(batch["x"], batch["meta"], batch["feature_affines"])[
            "prediction_dataset"
        ].float()
        target = batch["y"].float()
        history_mean = batch["x"][:, :, 2].float().mean(dim=1, keepdim=True)
        model_mean = prediction.mean(dim=1, keepdim=True)
        target_mean = target.mean(dim=1, keepdim=True)
        centered_target = target - target_mean
        slope = (centered_target * time).sum(dim=1, keepdim=True) / time_energy
        oracle_linear = target_mean + slope * time
        totals["model_sse"] += float((prediction - target).square().sum().cpu())
        totals["history_mean_sse"] += float((history_mean - target).square().sum().cpu())
        totals["oracle_window_mean_sse"] += float(centered_target.square().sum().cpu())
        totals["oracle_window_linear_sse"] += float((oracle_linear - target).square().sum().cpu())
        totals["model_window_mean_only_sse"] += float((model_mean - target).square().sum().cpu())
        totals["model_mean_to_target_mean_sse"] += float(
            (model_mean - target_mean).square().sum().cpu()
        )
        totals["target_within_window_sse"] += float(centered_target.square().sum().cpu())
        point_count += target.numel()
        window_count += target.shape[0]
        model_means.append(model_mean.cpu())
        target_means.append(target_mean.cpu())
    model_means_tensor = torch.cat(model_means).flatten().double()
    target_means_tensor = torch.cat(target_means).flatten().double()
    correlation = float(
        torch.corrcoef(torch.stack((model_means_tensor, target_means_tensor)))[0, 1]
    )
    result = {
        "model_mse": totals["model_sse"] / point_count,
        "history_mean_mse": totals["history_mean_sse"] / point_count,
        "oracle_window_mean_mse": totals["oracle_window_mean_sse"] / point_count,
        "oracle_window_linear_mse": totals["oracle_window_linear_sse"] / point_count,
        "model_window_mean_only_mse": totals["model_window_mean_only_sse"] / point_count,
        "model_mean_to_target_mean_mse": totals["model_mean_to_target_mean_sse"] / window_count,
        "model_target_window_mean_corr": correlation,
        "target_within_window_variance": totals["target_within_window_sse"] / point_count,
    }
    result["horizon_shape_gain_over_model_mean"] = (
        result["model_window_mean_only_mse"] - result["model_mse"]
    )
    return result


def main() -> None:
    audit_parser = argparse.ArgumentParser(description="Read-only V21 best-checkpoint audit")
    audit_parser.add_argument(
        "--run-dir",
        type=Path,
        default=project_root() / "method" / "V21" / "outputs" / "task5_v21_conditional_mean_seed2026",
    )
    audit_parser.add_argument(
        "--test-predictability-only",
        action="store_true",
        help="add a post-selection Test decomposition without running Test module ablations",
    )
    audit_args = audit_parser.parse_args()

    args = experiment_parser().parse_args(["--task", "task5", "--disable-speckle", "--device", "cuda"])
    args.project_root = str(project_root())
    data_config, model_config, train_config = configs_from_args(args)
    data, _ = build_experiment(args)
    train_dataset, _ = adapted_loader(data.train, train_config.eval_batch_size, train_config.seed, False)
    _, validation_loader = adapted_loader(data.val, train_config.eval_batch_size, train_config.seed, False)
    _, test_loader = adapted_loader(data.test, train_config.eval_batch_size, train_config.seed, False)
    target_mean, _ = fit_target_forecast_mean(
        train_dataset,
        model_config.target_mean_fit_samples,
        train_config.eval_batch_size,
        model_config.pred_len,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SeaClutterV21(model_config, target_mean=target_mean).to(device)
    checkpoint_path = audit_args.run_dir / "checkpoints" / "best_mse.pt"
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model"], strict=True)

    predictability_path = audit_args.run_dir / "predictability_bound_audit.json"
    if audit_args.test_predictability_only:
        validation = json.loads(predictability_path.read_text(encoding="utf-8"))
        test = _predictability_audit(model, test_loader, device)
        result = {
            "validation": validation,
            "test": test,
            "test_selection_role": "post-selection diagnostic only; no Test module ablation or tuning",
        }
        _write_json(predictability_path, result)
        print("test_predictability", test, flush=True)
        return

    conditions = {
        "baseline": _unchanged,
        "anchor_dynamics_neutral": lambda: _neutral_anchor_dynamics(model),
        "adapter_off": lambda: _zero_parameter(model.llm.task_adapter[-1].weight),
        "collapsed_query_roles": lambda: _collapse_query_roles(model),
        "target_mean_off": lambda: _zero_parameter(model.forecast_basis_mean),
    }
    results = {}
    for name, context in conditions.items():
        with context():
            results[name] = evaluate_basic(model, validation_loader, device, train_config)
        print(name, results[name], flush=True)

    mode_names = ("level", "linear", "transient_8", "transient_32", "transient_128", "transient_512")
    mode_results = {}
    for index, name in enumerate(mode_names):
        with _zero_forecast_mode(model, index):
            mode_results[name] = evaluate_basic(model, validation_loader, device, train_config)
        print("mode_off_" + name, mode_results[name], flush=True)
    results["mode_off"] = mode_results
    _write_json(audit_args.run_dir / "conditional_ablation_full_validation.json", results)

    predictability = _predictability_audit(model, validation_loader, device)
    _write_json(predictability_path, predictability)
    print("predictability", predictability, flush=True)


if __name__ == "__main__":
    main()

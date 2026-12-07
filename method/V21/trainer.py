from __future__ import annotations

import json
import math
import random
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Mapping, Optional

import numpy as np
import torch
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Subset

try:
    from .config import DataConfig, ModelConfig, TrainConfig, dataclass_dict
    from .data import ProviderSplit, adapted_loader
    from .diagnostics import training_representation_snapshot
    from .losses import forecast_objective
    from .metrics import ForecastMetrics, MetricTracker, write_json
    from .model import SeaClutterV21, interpretable_forecast_basis, restore_physical
except ImportError:
    from config import DataConfig, ModelConfig, TrainConfig, dataclass_dict
    from data import ProviderSplit, adapted_loader
    from diagnostics import training_representation_snapshot
    from losses import forecast_objective
    from metrics import ForecastMetrics, MetricTracker, write_json
    from model import SeaClutterV21, interpretable_forecast_basis, restore_physical


@dataclass
class ExperimentData:
    train: ProviderSplit
    val: ProviderSplit
    test: ProviderSplit
    external_test: Optional[ProviderSplit] = None


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class TrainableEMA:
    """Polyak average only the small trainable subset; frozen GPT weights are not duplicated."""

    def __init__(self, model: torch.nn.Module, decay: float, warmup_steps: int) -> None:
        self.decay = float(decay)
        self.warmup_steps = int(warmup_steps)
        self.updates = 0
        self.shadow = {
            name: parameter.detach().clone()
            for name, parameter in model.named_parameters()
            if parameter.requires_grad
        }

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        self.updates += 1
        decay = self.decay * (1.0 - math.exp(-float(self.updates) / float(self.warmup_steps)))
        for name, parameter in model.named_parameters():
            if name in self.shadow:
                self.shadow[name].lerp_(parameter.detach(), 1.0 - decay)

    @contextmanager
    def average_parameters(self, model: torch.nn.Module):
        backup = {}
        with torch.no_grad():
            for name, parameter in model.named_parameters():
                if name in self.shadow:
                    backup[name] = parameter.detach().clone()
                    parameter.copy_(self.shadow[name])
        try:
            yield
        finally:
            with torch.no_grad():
                for name, parameter in model.named_parameters():
                    if name in backup:
                        parameter.copy_(backup[name])

    def state_dict(self) -> Dict[str, object]:
        return {
            "updates": int(self.updates),
            "shadow": {name: value.detach().cpu() for name, value in self.shadow.items()},
        }

    def load_state_dict(self, state: Mapping[str, object], device: torch.device) -> None:
        shadow = state.get("shadow")
        if not isinstance(shadow, Mapping) or set(shadow) != set(self.shadow):
            raise ValueError("V21 EMA state does not match the trainable parameter set")
        self.updates = int(state.get("updates", 0))
        self.shadow = {name: value.to(device=device).clone() for name, value in shadow.items()}


def _device(config: TrainConfig) -> torch.device:
    requested = config.device.lower()
    if requested.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError(
                "V21 formal runs require CUDA, but the requested CUDA device is unavailable; "
                "use --device cpu only for an explicitly non-formal smoke test."
            )
        return torch.device(config.device)
    return torch.device("cpu")


def _to_device(batch: Mapping[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    return {name: value.to(device, non_blocking=True) for name, value in batch.items()}


def _save_checkpoint(
    path: Path,
    model: SeaClutterV21,
    optimizer: Adam,
    scheduler: CosineAnnealingLR,
    epoch: int,
    validation: Mapping[str, object],
    best_mse: float,
    early_state: Mapping[str, object],
    data_generator: Optional[torch.Generator],
    ema_state: Mapping[str, object],
) -> None:
    payload = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "epoch": int(epoch),
        "validation": dict(validation),
        "best_mse": float(best_mse),
        "early_state": dict(early_state),
        "ema": dict(ema_state),
        "rng_state": {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch_cpu": torch.get_rng_state(),
            "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            "data_loader": data_generator.get_state() if data_generator is not None else None,
        },
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def _load_checkpoint(path: Path, model: SeaClutterV21, device: torch.device) -> Mapping[str, object]:
    payload = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(payload["model"], strict=True)
    return payload


def _restore_rng_state(payload: Mapping[str, object], data_generator: Optional[torch.Generator]) -> None:
    state = payload.get("rng_state")
    if not isinstance(state, Mapping):
        raise ValueError("V21 checkpoint is missing the required RNG state")
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"].cpu())
    cuda_state = state.get("torch_cuda", [])
    if torch.cuda.is_available() and cuda_state:
        torch.cuda.set_rng_state_all([value.cpu() for value in cuda_state])
    loader_state = state.get("data_loader")
    if data_generator is not None and loader_state is not None:
        data_generator.set_state(loader_state.cpu())


@torch.no_grad()
def evaluate_basic(
    model: SeaClutterV21, loader: DataLoader, device: torch.device, config: TrainConfig
) -> Dict[str, object]:
    model.eval()
    sse = 0.0
    sae = 0.0
    count = 0
    segment_sse = np.zeros(4, dtype=np.float64)
    segment_count = np.zeros(4, dtype=np.int64)
    boundaries = ((0, 16), (16, 32), (32, 48), (48, 64))
    for batch_index, cpu_batch in enumerate(loader):
        if config.max_eval_batches and batch_index >= config.max_eval_batches:
            break
        batch = _to_device(cpu_batch, device)
        prediction = model(batch["x"], batch["meta"], batch["feature_affines"])["prediction_dataset"].float()
        error = prediction - batch["y"].float()
        sse += float(error.square().sum().cpu())
        sae += float(error.abs().sum().cpu())
        count += error.numel()
        for index, (start, end) in enumerate(boundaries):
            segment_sse[index] += float(error[:, start:end].square().sum().cpu())
            segment_count[index] += error[:, start:end].numel()
    mse = sse / max(count, 1)
    result: Dict[str, object] = {
        "normalized_mse": mse,
        "normalized_mae": sae / max(count, 1),
        "normalized_rmse": math.sqrt(mse),
    }
    for index, name in enumerate(("1_16", "17_32", "33_48", "49_64")):
        result[f"normalized_mse_{name}"] = float(segment_sse[index] / max(segment_count[index], 1))
    return result


@torch.no_grad()
def evaluate_full(
    model: SeaClutterV21, loader: DataLoader, device: torch.device, config: TrainConfig
) -> Dict[str, object]:
    model.eval()
    tracker = ForecastMetrics()
    for batch_index, cpu_batch in enumerate(loader):
        if config.max_eval_batches and batch_index >= config.max_eval_batches:
            break
        batch = _to_device(cpu_batch, device)
        outputs = model(batch["x"], batch["meta"], batch["feature_affines"])
        tracker.update(outputs, batch["y"])
    return tracker.finalize()


def _early_update(state: Dict[str, object], value: float, epoch: int, config: TrainConfig) -> bool:
    best = float(state["best_val_mse"])
    if math.isfinite(value) and value < best - config.early_stop_min_delta:
        state["best_val_mse"] = float(value)
        state["bad_epochs"] = 0
    elif epoch > config.early_stop_warmup_epochs:
        state["bad_epochs"] = int(state["bad_epochs"]) + 1
    should_stop = epoch > config.early_stop_warmup_epochs and int(state["bad_epochs"]) >= config.early_stop_patience
    if should_stop:
        state["stopped_epoch"] = int(epoch)
    return should_stop


def _append_jsonl(path: Path, row: Mapping[str, object]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(dict(row), ensure_ascii=False) + "\n")


def training_group_weights(dataset: torch.utils.data.Dataset) -> tuple[torch.Tensor, Dict[str, object]]:
    group_ids = np.asarray([int(group) for group, _ in dataset.index_map], dtype=np.int64)
    if group_ids.size == 0 or np.any(group_ids < 0):
        raise ValueError("V21 requires non-negative source groups in the training index map")
    groups, counts = np.unique(group_ids, return_counts=True)
    weights = np.zeros(int(groups.max()) + 1, dtype=np.float32)
    weights[groups] = float(group_ids.size) / (float(groups.size) * counts.astype(np.float64))
    return torch.from_numpy(weights), {
        "groups": int(groups.size),
        "samples": int(group_ids.size),
        "minimum_group_samples": int(counts.min()),
        "maximum_group_samples": int(counts.max()),
        "minimum_sample_weight": float(weights[groups].min()),
        "maximum_sample_weight": float(weights[groups].max()),
        "formula": "N / (G * n_g); minibatch mean is an unbiased equal-group risk estimator",
    }


@torch.no_grad()
def fit_target_forecast_mean(
    dataset: torch.utils.data.Dataset, fit_samples: int, batch_size: int, pred_len: int
) -> tuple[torch.Tensor, Dict[str, object]]:
    mean, _, _, report = fit_target_forecast_statistics(
        dataset,
        fit_samples,
        batch_size,
        interpretable_forecast_basis(pred_len),
        response_bound=0.43 * 0.60,
        scale_floor_ratio=0.10,
    )
    return mean, report


@torch.no_grad()
def fit_target_forecast_statistics(
    dataset: torch.utils.data.Dataset,
    fit_samples: int,
    batch_size: int,
    basis: torch.Tensor,
    response_bound: float,
    scale_floor_ratio: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, object]]:
    """Fit the correction mean and diagonal six-mode scale on training windows only."""
    count = min(int(fit_samples), len(dataset))
    indices = np.linspace(0, len(dataset) - 1, count, dtype=np.int64).tolist()
    loader = DataLoader(Subset(dataset, indices), batch_size=batch_size, shuffle=False)
    total = None
    coefficient_total = None
    coefficient_square_total = None
    seen = 0
    for batch in loader:
        affines = batch["feature_affines"].float()
        history = restore_physical(batch["x"].float(), affines)
        target_dataset = batch["y"].float()
        target_raw = restore_physical(
            torch.stack((target_dataset, target_dataset, target_dataset), dim=-1), affines
        )[:, :, 2]
        anchor = history[:, :, 2].mean(dim=1, keepdim=True).clamp_min(1e-7)
        correction = torch.log(target_raw.clamp_min(1e-7) / anchor).double()
        batch_sum = correction.sum(dim=0)
        total = batch_sum if total is None else total + batch_sum
        bounded = correction.clamp(-float(response_bound), float(response_bound))
        coefficients = bounded @ basis.double() / float(basis.shape[0])
        coefficient_sum = coefficients.sum(dim=0)
        coefficient_square_sum = coefficients.square().sum(dim=0)
        coefficient_total = (
            coefficient_sum if coefficient_total is None else coefficient_total + coefficient_sum
        )
        coefficient_square_total = (
            coefficient_square_sum
            if coefficient_square_total is None
            else coefficient_square_total + coefficient_square_sum
        )
        seen += int(correction.shape[0])
    if total is None or coefficient_total is None or coefficient_square_total is None or seen == 0:
        raise ValueError("cannot fit the V21 target mean from an empty training dataset")
    mean = (total / float(seen)).float()
    coefficient_center = coefficient_total / float(seen)
    coefficient_variance = (
        coefficient_square_total / float(seen) - coefficient_center.square()
    ).clamp_min(0.0)
    raw_scale = coefficient_variance.sqrt()
    scale_floor = raw_scale.max().clamp_min(1e-8) * float(scale_floor_ratio)
    coefficient_scale = raw_scale.clamp_min(scale_floor)
    return mean, coefficient_center.float(), coefficient_scale.float(), {
        "mode": "fixed multiscale basis plus train-only correction mean and diagonal coefficient scale",
        "fit_samples": int(seen),
        "uses_future_training_targets": True,
        "uses_validation_or_test": False,
        "mean_rms": float(mean.square().mean().sqrt()),
        "mean_abs_max": float(mean.abs().max()),
        "coefficient_center": coefficient_center.float().tolist(),
        "coefficient_raw_scale": raw_scale.float().tolist(),
        "coefficient_scale": coefficient_scale.float().tolist(),
        "coefficient_scale_floor": float(scale_floor),
        "response_bound": float(response_bound),
    }


def stratified_exemplar_indices(
    dataset: torch.utils.data.Dataset, bank_size: int
) -> tuple[list[int], Dict[str, object]]:
    group_ids = np.asarray([int(group) for group, _ in dataset.index_map], dtype=np.int64)
    groups = np.unique(group_ids)
    if bank_size < len(groups):
        raise ValueError("V21 exemplar bank must contain at least one window from every training group")
    base, remainder = divmod(int(bank_size), int(len(groups)))
    selected: list[int] = []
    per_group: Dict[str, int] = {}
    for position, group in enumerate(groups):
        candidates = np.flatnonzero(group_ids == group)
        count = base + int(position < remainder)
        if len(candidates) < count:
            raise ValueError("V21 exemplar bank request exceeds a training group's window count")
        offsets = np.linspace(0, len(candidates) - 1, count, dtype=np.int64)
        chosen = candidates[offsets].tolist()
        selected.extend(chosen)
        per_group[str(int(group))] = len(chosen)
    return selected, {
        "size": int(len(selected)),
        "selection": "deterministic equal-group uniform windows",
        "per_group": per_group,
        "uses_validation_or_test": False,
    }


@torch.no_grad()
def install_training_exemplar_bank(
    model: SeaClutterV21,
    dataset: torch.utils.data.Dataset,
    batch_size: int,
) -> Dict[str, object]:
    indices, report = stratified_exemplar_indices(dataset, model.config.exemplar_bank_size)
    loader = DataLoader(Subset(dataset, indices), batch_size=batch_size, shuffle=False)
    patches_all = []
    physics_all = []
    metadata_all = []
    coefficients_all = []
    sample_indices_all = []
    groups_all = []
    basis = model.forecast_basis.float()
    bound = float(model.config.output_shrinkage * model.config.texture_log_limit)
    for batch in loader:
        affines = batch["feature_affines"].float()
        coordinates, physics, _, patches = model.physical_inputs(batch["x"].float(), affines)
        target_dataset = batch["y"].float()
        target_raw = restore_physical(
            torch.stack((target_dataset, target_dataset, target_dataset), dim=-1), affines
        )[:, :, 2]
        anchor = coordinates["amplitude"].mean(dim=1, keepdim=True).clamp_min(1e-7)
        target_log = torch.log(target_raw.clamp_min(1e-7) / anchor).clamp(-bound, bound)
        coefficients = target_log @ basis / float(basis.shape[0])
        patches_all.append(patches)
        physics_all.append(physics)
        metadata_all.append(batch["meta"].float())
        coefficients_all.append(coefficients)
        sample_indices_all.append(batch["sample_index"].long())
        groups_all.append(batch["group"].long())
    model.install_exemplar_bank(
        torch.cat(patches_all),
        torch.cat(physics_all),
        torch.cat(metadata_all),
        torch.cat(coefficients_all),
        torch.cat(sample_indices_all),
        torch.cat(groups_all),
    )
    report.update(
        {
            "retrieval_key": "14 observable metadata coordinates plus 68 history-only physical features",
            "retrieval_distance": (
                "Euclidean distance after bank-only diagonal standardization; metadata and physical blocks each "
                "use a 10% within-block maximum-scale floor"
            ),
            "examples_per_query": int(model.config.exemplar_count),
            "outcome_representation": "six train-whitened coefficients in the unchanged V20 forecast basis",
            "query_future_used_for_retrieval": False,
        }
    )
    return report


def train_experiment(
    run_name: str,
    output_dir: Path,
    data: ExperimentData,
    data_config: DataConfig,
    model_config: ModelConfig,
    train_config: TrainConfig,
    metadata: Mapping[str, object],
) -> Dict[str, object]:
    if model_config.tuning_mode != train_config.tuning_mode:
        raise ValueError("ModelConfig and TrainConfig must agree on tuning_mode")
    data_config.validate()
    model_config.validate()
    train_config.validate()
    set_seed(train_config.seed)
    output_dir = Path(output_dir)
    configuration_path = output_dir / "configuration.json"
    config_contract = dataclass_dict(data_config, model_config, train_config)
    config_contract["TrainConfig"]["resume"] = False
    if output_dir.exists() and any(output_dir.iterdir()) and not train_config.resume:
        raise FileExistsError(f"refusing to mix a new V21 run with existing artifacts: {output_dir}")
    if train_config.resume:
        if not configuration_path.exists():
            raise FileNotFoundError(f"cannot resume V21 without {configuration_path}")
        previous = json.loads(configuration_path.read_text(encoding="utf-8"))
        expected = json.loads(json.dumps(config_contract, default=str))
        previous_config = dict(previous.get("config", {}))
        previous_config.setdefault("ModelConfig", {}).setdefault("tuning_mode", False)
        previous_train = previous_config.setdefault("TrainConfig", {})
        previous_train.setdefault("tuning_mode", False)
        previous_train.setdefault("skip_test", False)
        if previous.get("run_name") != run_name or previous_config != expected:
            raise ValueError("V21 resume run name or configuration does not match the original run")
    checkpoint_dir = output_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    history_path = output_dir / "history.jsonl"
    representation_history_path = output_dir / "representation_history.jsonl"

    train_dataset, train_loader = adapted_loader(data.train, train_config.batch_size, train_config.seed, True)
    _, representation_loader = adapted_loader(data.train, min(16, train_config.eval_batch_size), train_config.seed, False)
    representation_cpu_batch = next(iter(representation_loader))
    _, validation_loader = adapted_loader(data.val, train_config.eval_batch_size, train_config.seed, False)
    test_loader = None
    if not train_config.skip_test:
        _, test_loader = adapted_loader(data.test, train_config.eval_batch_size, train_config.seed, False)
    external_loader = None
    if data.external_test is not None and not train_config.skip_test:
        _, external_loader = adapted_loader(data.external_test, train_config.eval_batch_size, train_config.seed, False)

    device = _device(train_config)
    group_weights_cpu, group_weight_report = training_group_weights(train_dataset)
    group_weights = group_weights_cpu.to(device=device)
    # Keep V18's fixed basis. Training labels only set its correction mean and diagonal
    # coefficient scale; no validation/test target enters either statistic.
    forecast_basis = interpretable_forecast_basis(model_config.pred_len)
    target_mean, coefficient_center, coefficient_scale, target_basis_report = fit_target_forecast_statistics(
        train_dataset,
        model_config.target_mean_fit_samples,
        train_config.eval_batch_size,
        forecast_basis,
        response_bound=model_config.output_shrinkage * model_config.texture_log_limit,
        scale_floor_ratio=model_config.coefficient_scale_floor_ratio,
    )
    target_basis_report["basis"] = "six fixed orthogonal level/trend/multiscale-transient modes"
    target_basis_report["pca_enabled"] = False
    model = SeaClutterV21(
        model_config,
        target_basis=forecast_basis,
        target_mean=target_mean,
        target_coefficient_center=coefficient_center,
        target_coefficient_scale=coefficient_scale,
    )
    exemplar_bank_report = None
    if model_config.use_exemplar_prompt:
        exemplar_bank_report = install_training_exemplar_bank(
            model, train_dataset, train_config.eval_batch_size
        )
    model = model.to(device)
    named_parameters = [(name, parameter) for name, parameter in model.named_parameters() if parameter.requires_grad]
    parameters = [parameter for _, parameter in named_parameters]
    optimizer = Adam(
        parameters,
        lr=train_config.learning_rate,
        weight_decay=train_config.weight_decay,
    )
    scheduler = CosineAnnealingLR(
        optimizer, T_max=train_config.cosine_t_max, eta_min=train_config.cosine_eta_min
    )
    ema = TrainableEMA(model, train_config.ema_decay, train_config.ema_warmup_steps)
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    llm_trainable = sum(parameter.numel() for parameter in model.llm.parameters() if parameter.requires_grad)
    gpt_backbone_trainable = (
        sum(parameter.numel() for parameter in model.llm.backbone.parameters() if parameter.requires_grad)
        if model.llm.use_llm
        else 0
    )
    write_json(
        configuration_path,
        {
            "run_name": run_name,
            "method": (
                "V21 retrieval-conditioned in-context reprogramming: V20 physics tokens, a fixed physical prompt, "
                "two training-only retrieved numeric examples, fully frozen GPT-2, four-query decoding, six "
                "interpretable forecast modes, fixed shrinkage, and warm-started long EMA"
                + (" with parameter-free Wiener speckle moments" if model_config.enable_speckle else " (pure LLM path)")
            ),
            "training_stage_count": 1,
            "formal_result_eligible": not train_config.test_mode and not train_config.skip_test,
            "tuning_contract": {
                "enabled": train_config.tuning_mode,
                "test_skipped": train_config.skip_test,
                "model_structure_changed": False,
                "selection_metric": "validation normalized MSE",
            },
            "primary_target": "provider-scaled future amplitude; identical windows and scale as V12/LSTM",
            "objective": (
                "source-group-balanced 64-point amplitude MSE plus 5e-4 train-whitened six-mode Huber and "
                "1e-4 trust-region regularization on the metadata condition adapter"
            ),
            "input_contract": "historical I/Q/amplitude and metadata only; no future I/Q field exists in V21 batches",
            "representation_contract": (
                "five global family tokens including explicit anchor dynamics, one metadata token, thirty-two temporal "
                "family tokens, and four role-specific forecast queries; each retrieved example uses the same 38 "
                "content tokens plus six train-whitened future-mode tokens; all numeric tokens share the same "
                "fixed-anchor full-rank orthogonal reprogramming"
            ),
            "query_decoding_contract": (
                "the four projected 160-dimensional query states are concatenated into one 640-dimensional vector "
                "and mapped directly to six forecast coefficients by Linear(640, 6); no query gate, pooling, or "
                "learned aggregation is used"
            ),
            "forecast_response_contract": (
                "six interpretable level/trend/transient modes, uniformly sampled train-only correction mean and "
                "diagonal coefficient scale, bounded 0.60*tanh response, arithmetic historical mean anchor, and "
                "fixed audited shrinkage 0.43"
            ),
            "conditional_speckle_contract": (
                "historical I/Q only; EMA32 texture separation and a 0.10-shrunk Hermitian Toeplitz covariance; "
                "closed-form Wiener conditional mean and variance without free recursion; Rician amplitude ratio "
                "is diagnostic only and is not multiplied into the primary conditional-mean forecast"
                if model_config.enable_speckle
                else "disabled: no speckle function is called and no speckle output enters loss or evaluation"
            ),
            "probability_diagnostic_contract": (
                "dimensionless physical-amplitude Rician NLL uses the existing future amplitude label only; "
                "reported as a detached metric and excluded from optimization"
                if model_config.enable_speckle
                else "disabled in pure LLM mode"
            ),
            "representation_monitor_contract": {
                "enabled": True,
                "batch_size": int(representation_cpu_batch["x"].shape[0]),
                "source": "fixed deterministic training inputs",
                "schedule": "initialization and every completed epoch",
                "selection_role": "diagnostic only; excluded from loss, early stopping, and checkpoint selection",
                "validation_or_test_used": False,
            },
            "llm_contract": (
                "all GPT-2 parameters and all textual prompt embeddings remain frozen; only the numeric interface, "
                "example outcome encoding, and four query states are trained; no soft prompt, LoRA, or full-model "
                "update is used"
            ),
            "removed_from_v12": [
                "future-IQ auxiliary likelihood",
                "gradient surgery",
                "mean pooling and recent-block pooling",
            ],
            "fairness": {
                "optimization_hyperparameters": (
                    "fixed V21 64-step protocol; matched controls must use the same hyperparameters"
                ),
                "test_selection": "test untouched until validation-MSE checkpoint selection",
                "precision": "FP32",
                "registered_lstm_information_match": False,
                "matched_information_lstm_required": "features=MS, enc_in=18, c_out=1",
            },
            "parameter_counts": {
                "total": total,
                "trainable": trainable,
                "llm_interface_trainable": llm_trainable,
                "gpt_backbone_trainable": gpt_backbone_trainable,
            },
            "target_basis_fit": target_basis_report,
            "exemplar_bank": exemplar_bank_report,
            "group_balanced_objective": group_weight_report,
            "ema_contract": {
                "decay": train_config.ema_decay,
                "warmup_steps": train_config.ema_warmup_steps,
                "scope": "trainable parameters only",
                "validation_and_best_checkpoint_use_ema": True,
                "last_checkpoint_keeps_raw_training_weights_and_ema_state": True,
            },
            "task": dict(metadata),
            "config": config_contract,
            "data": {
                "train": train_dataset.describe(),
                "validation_samples": len(data.val.dataset),
                "test_samples": len(data.test.dataset),
                "train_iterations": len(train_loader),
            },
        },
    )

    start_epoch = 0
    best_mse = float("inf")
    early_state: Dict[str, object] = {"best_val_mse": float("inf"), "bad_epochs": 0, "stopped_epoch": 0}
    last_path = checkpoint_dir / "last.pt"
    if train_config.resume:
        if not last_path.exists():
            raise FileNotFoundError(f"cannot resume V21 without {last_path}")
        payload = _load_checkpoint(last_path, model, device)
        optimizer.load_state_dict(payload["optimizer"])
        scheduler.load_state_dict(payload["scheduler"])
        start_epoch = int(payload["epoch"]) + 1
        best_mse = float(payload["best_mse"])
        early_state.update(payload["early_state"])
        ema.load_state_dict(payload["ema"], device)
        _restore_rng_state(payload, train_loader.generator)

    print(
        f"[V21] run={run_name} device={device} samples={len(train_dataset)} iters={len(train_loader)} "
        f"parameters={total:,}/{trainable:,} llm_interface_trainable={llm_trainable:,} "
        f"gpt_backbone_trainable={gpt_backbone_trainable:,}",
        flush=True,
    )
    representation_batch = _to_device(representation_cpu_batch, device)
    if not train_config.resume:
        initial_snapshot = training_representation_snapshot(model, representation_batch, epoch=0)
        _append_jsonl(representation_history_path, initial_snapshot)
        print(
            "[representation] epoch=0 "
            f"programmed_rank={initial_snapshot['programmed_tokens']['effective_rank']:.4f} "
            f"query_rank={initial_snapshot['concatenated_query_state']['effective_rank']:.4f} "
            f"coefficient_rank={initial_snapshot['forecast_coefficients']['effective_rank']:.4f}",
            flush=True,
        )
    completed_epoch = start_epoch
    for epoch in range(start_epoch, train_config.epochs):
        model.train()
        tracker = MetricTracker()
        started = time.time()
        for batch_index, cpu_batch in enumerate(train_loader):
            if train_config.max_train_batches and batch_index >= train_config.max_train_batches:
                break
            batch = _to_device(cpu_batch, device)
            optimizer.zero_grad(set_to_none=True)
            outputs = model(
                batch["x"],
                batch["meta"],
                batch["feature_affines"],
                sample_indices=batch["sample_index"],
            )
            loss = forecast_objective(
                outputs,
                batch["y"],
                groups=batch["group"] if train_config.group_balanced_mse else None,
                sample_weights=(
                    group_weights.index_select(0, batch["group"])
                    if train_config.group_balanced_mse
                    else None
                ),
                coefficient_weight=train_config.coefficient_loss_weight,
                adapter_regularization_weight=train_config.adapter_regularization_weight,
            )
            loss.primary.backward()
            torch.nn.utils.clip_grad_norm_(parameters, train_config.gradient_clip)
            optimizer.step()
            ema.update(model)
            tracker.update(loss.metrics, batch["x"].shape[0])
            if batch_index % train_config.log_interval == 0:
                print(
                    f"[train] epoch={epoch + 1}/{train_config.epochs} batch={batch_index}/{len(train_loader)} "
                    f"mse={float(loss.metrics['loss_amplitude_mse']):.7f} "
                    f"objective={float(loss.primary.detach()):.7f} lr={optimizer.param_groups[0]['lr']:.10f}",
                    flush=True,
                )

        with ema.average_parameters(model):
            validation = evaluate_basic(model, validation_loader, device, train_config)
            representation_snapshot = training_representation_snapshot(
                model, representation_batch, epoch=epoch + 1
            )
            mse = float(validation["normalized_mse"])
            checkpoint_improved = mse < best_mse
            if checkpoint_improved:
                best_mse = mse
            should_stop = _early_update(early_state, mse, epoch + 1, train_config)
            if checkpoint_improved:
                _save_checkpoint(
                    checkpoint_dir / "best_mse.pt",
                    model,
                    optimizer,
                    scheduler,
                    epoch,
                    validation,
                    best_mse,
                    early_state,
                    train_loader.generator,
                    ema.state_dict(),
                )
        _append_jsonl(representation_history_path, representation_snapshot)
        row = {
            "epoch": epoch + 1,
            "seconds": time.time() - started,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "train": tracker.compute(),
            "validation": validation,
            "best_validation_mse": best_mse,
            "checkpoint_improved": checkpoint_improved,
            "early_stopping": dict(early_state),
            "representation_monitor_epoch": epoch + 1,
        }
        _append_jsonl(history_path, row)
        print(
            f"[epoch] {epoch + 1}/{train_config.epochs} val_mse={mse:.8f} "
            f"val_mae={float(validation['normalized_mae']):.8f} best={best_mse:.8f} "
            f"bad_epochs={early_state['bad_epochs']}/{train_config.early_stop_patience}",
            flush=True,
        )
        print(
            f"[representation] epoch={epoch + 1} "
            f"programmed_rank={representation_snapshot['programmed_tokens']['effective_rank']:.4f} "
            f"query_rank={representation_snapshot['concatenated_query_state']['effective_rank']:.4f} "
            f"coefficient_rank={representation_snapshot['forecast_coefficients']['effective_rank']:.4f} "
            f"reprogrammed_coordinate_rank={representation_snapshot.get('reprogramming_coefficients', {}).get('coordinates', {}).get('effective_rank', 0.0):.4f}",
            flush=True,
        )
        completed_epoch = epoch + 1
        scheduler.step()
        _save_checkpoint(
            last_path,
            model,
            optimizer,
            scheduler,
            epoch,
            validation,
            best_mse,
            early_state,
            train_loader.generator,
            ema.state_dict(),
        )
        if should_stop:
            print(f"[early_stop] epoch={epoch + 1}", flush=True)
            break

    best_path = checkpoint_dir / "best_mse.pt"
    if not best_path.exists():
        raise RuntimeError("V21 training produced no finite validation checkpoint")
    selected = _load_checkpoint(best_path, model, device)
    validation_full = evaluate_full(model, validation_loader, device, train_config)
    test_full = evaluate_full(model, test_loader, device, train_config) if test_loader else None
    task5_reference = None
    if metadata.get("name") == "chronological_64_step" and test_full is not None:
        task5_reference = {
            "name": "64-step LSTM reference",
            "status": "not yet available",
            "required_protocol": "seq_len=64, label_len=64, pred_len=64",
            "historical_64_to_512_reference_comparable": False,
            "superiority_claim_allowed": False,
            "required_control": "LSTM features=MS, enc_in=18, c_out=1",
        }
    result: Dict[str, object] = {
        "formal_result_eligible": not train_config.test_mode and not train_config.skip_test,
        "result_scope": (
            "validation-only tuning candidate"
            if train_config.skip_test
            else ("formal protocol" if not train_config.test_mode else "limited-batch test only; no scientific claim")
        ),
        "selected_checkpoint": "best_mse.pt",
        "selected_epoch": int(selected["epoch"]) + 1,
        "completed_epochs": completed_epoch,
        "test_role": metadata.get("test_role", "in_domain_test"),
        "selection_validation": selected["validation"],
        "validation_full": validation_full,
        "test": test_full,
        "external_test": evaluate_full(model, external_loader, device, train_config) if external_loader else None,
        "representation_monitor": {
            "path": "representation_history.jsonl",
            "selection_role": "diagnostic only",
            "uses_validation_or_test": False,
        },
        "registered_amplitude_only_lstm_reference": task5_reference,
        "reaches_validation_goal": None,
        "reaches_test_goal": None,
        "goal_status": "requires a newly registered 64/64/64 LSTM control",
    }
    result_name = "tuning_result.json" if train_config.skip_test else "final_results.json"
    write_json(output_dir / result_name, result)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    return result


def evaluate_selected_experiment(
    run_name: str,
    output_dir: Path,
    checkpoint_path: Path,
    data: ExperimentData,
    data_config: DataConfig,
    model_config: ModelConfig,
    train_config: TrainConfig,
    metadata: Mapping[str, object],
) -> Dict[str, object]:
    """Evaluate Test once after a full-budget tuning checkpoint wins on Validation."""
    if not train_config.tuning_mode or train_config.skip_test:
        raise ValueError("selected checkpoint evaluation requires tuning_mode without skip_test")
    if train_config.epochs != 100 or train_config.max_train_batches or train_config.max_eval_batches:
        raise ValueError("only a full-budget V21 tuning checkpoint may be evaluated on Test")
    data_config.validate()
    model_config.validate()
    train_config.validate()
    output_dir = Path(output_dir)
    configuration_path = output_dir / "configuration.json"
    if not configuration_path.exists():
        raise FileNotFoundError(f"selected V21 run is missing {configuration_path}")
    source_configuration = json.loads(configuration_path.read_text(encoding="utf-8"))
    source_config = source_configuration.get("config", {})
    source_model = source_config.get("ModelConfig", {})
    expected_model = json.loads(json.dumps(dataclass_dict(model_config)["ModelConfig"], default=str))
    if source_model != expected_model:
        raise ValueError("selected checkpoint ModelConfig does not match the requested tuned V21 profile")
    source_train = source_config.get("TrainConfig", {})
    required_source_train = {
        "epochs": 100,
        "batch_size": train_config.batch_size,
        "eval_batch_size": train_config.eval_batch_size,
        "learning_rate": train_config.learning_rate,
        "weight_decay": train_config.weight_decay,
        "gradient_clip": train_config.gradient_clip,
        "cosine_t_max": train_config.cosine_t_max,
        "cosine_eta_min": train_config.cosine_eta_min,
        "early_stop_warmup_epochs": train_config.early_stop_warmup_epochs,
        "early_stop_patience": train_config.early_stop_patience,
        "early_stop_min_delta": train_config.early_stop_min_delta,
        "seed": train_config.seed,
        "max_train_batches": 0,
        "max_eval_batches": 0,
        "ema_decay": train_config.ema_decay,
        "ema_warmup_steps": train_config.ema_warmup_steps,
        "tuning_mode": True,
        "skip_test": True,
    }
    mismatches = {
        name: {"checkpoint_run": source_train.get(name), "evaluation_request": expected}
        for name, expected in required_source_train.items()
        if source_train.get(name) != expected
    }
    if mismatches:
        raise ValueError(f"selected checkpoint is not a matching full-budget validation-only run: {mismatches}")
    final_path = output_dir / "final_results.json"
    if final_path.exists():
        raise FileExistsError(f"selected V21 Test result already exists: {final_path}")

    device = _device(train_config)
    model = SeaClutterV21(model_config).to(device)
    selected = _load_checkpoint(Path(checkpoint_path), model, device)
    _, validation_loader = adapted_loader(data.val, train_config.eval_batch_size, train_config.seed, False)
    _, test_loader = adapted_loader(data.test, train_config.eval_batch_size, train_config.seed, False)
    external_loader = None
    if data.external_test is not None:
        _, external_loader = adapted_loader(data.external_test, train_config.eval_batch_size, train_config.seed, False)
    validation_full = evaluate_full(model, validation_loader, device, train_config)
    test_full = evaluate_full(model, test_loader, device, train_config)
    result: Dict[str, object] = {
        "formal_result_eligible": True,
        "result_scope": "full-budget tuned V21 selected exclusively by validation MSE",
        "run_name": run_name,
        "selected_checkpoint": str(Path(checkpoint_path).resolve()),
        "selected_epoch": int(selected["epoch"]) + 1,
        "selection_validation": selected["validation"],
        "validation_full": validation_full,
        "test": test_full,
        "external_test": evaluate_full(model, external_loader, device, train_config) if external_loader else None,
        "test_evaluation_count": 1,
        "task": dict(metadata),
    }
    write_json(final_path, result)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    return result

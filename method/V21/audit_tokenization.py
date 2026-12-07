from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable

import numpy as np
import torch

try:
    from .config import ModelConfig, project_root
    from .data import adapted_loader
    from .diagnostics import effective_rank
    from .experiments import _args, _split
    from .metrics import write_json
    from .model import (
        global_iq_features,
        patch_iq_features,
        restore_physical,
        robust_iq_coordinates,
        stable_multiscale_basis,
        temporal_iq_channels,
    )
    from .run_experiment import parser
except ImportError:
    from config import ModelConfig, project_root
    from data import adapted_loader
    from diagnostics import effective_rank
    from experiments import _args, _split
    from metrics import write_json
    from model import (
        global_iq_features,
        patch_iq_features,
        restore_physical,
        robust_iq_coordinates,
        stable_multiscale_basis,
        temporal_iq_channels,
    )
    from run_experiment import parser


CANDIDATE_NAMES = ("nonoverlap_flatten", "causal_lapped_mdct", "local_physical_state")


def mdct_analysis_matrix() -> torch.Tensor:
    half = 8
    sample = torch.arange(2 * half, dtype=torch.float64)
    mode = torch.arange(half, dtype=torch.float64)
    window = torch.sin(math.pi * (sample + 0.5) / (2.0 * half))
    matrix = math.sqrt(2.0 / half) * torch.cos(
        math.pi
        / half
        * (sample[None, :] + 0.5 + half / 2.0)
        * (mode[:, None] + 0.5)
    )
    return (matrix * window).float()


def nonoverlap_tokens(channels: torch.Tensor, config: ModelConfig) -> torch.Tensor:
    patches = patch_iq_features(channels, config)
    return patches.reshape(patches.shape[0], 8, -1)


def causal_lapped_tokens(channels: torch.Tensor, analysis: torch.Tensor) -> torch.Tensor:
    left = channels[:, :1].expand(-1, 8, -1)
    padded = torch.cat([left, channels], dim=1)
    windows = padded.unfold(1, 16, 8).permute(0, 1, 3, 2)
    coefficients = torch.einsum("kn,bfnc->bfkc", analysis.to(channels), windows)
    return coefficients.reshape(channels.shape[0], 8, -1)


def _orthogonal_polynomials(length: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    time = torch.linspace(-1.0, 1.0, length, device=device, dtype=dtype)
    design = torch.stack([torch.ones_like(time), time, time.square()], dim=1)
    basis, _ = torch.linalg.qr(design, mode="reduced")
    return basis


def local_physical_state_tokens(channels: torch.Tensor) -> torch.Tensor:
    patches = channels.reshape(channels.shape[0], 8, 8, 23)
    basis = _orthogonal_polynomials(8, channels.device, channels.dtype)
    level = basis[:, 0]
    slope = basis[:, 1]

    amplitude = patches[..., 0]
    amplitude_coefficients = torch.einsum("bft,tk->bfk", amplitude, basis)
    amplitude_median = amplitude.median(dim=2, keepdim=True).values
    amplitude_mad = (amplitude - amplitude_median).abs().median(dim=2).values.unsqueeze(-1)
    amplitude_state = torch.cat([amplitude_coefficients, amplitude_mad], dim=-1)

    texture = patches[..., 1:6]
    texture_endpoint = texture[:, :, -1]
    texture_slope = torch.einsum("bftc,t->bfc", texture, slope)
    texture_state = torch.cat([texture_endpoint, texture_slope], dim=-1)

    innovation = patches[..., 6:11]
    innovation_mean = torch.einsum("bftc,t->bfc", innovation, level)
    innovation_rms = innovation.square().mean(dim=2).sqrt()
    innovation_median = innovation.median(dim=2, keepdim=True).values
    innovation_mad = (innovation - innovation_median).abs().median(dim=2).values
    innovation_state = torch.cat([innovation_mean, innovation_rms, innovation_mad], dim=-1)

    products = patches[..., 11:23].reshape(channels.shape[0], 8, 8, 4, 3)
    product_mean = products.mean(dim=2)
    product_slope = torch.einsum("bftlc,t->bflc", products[..., :2], slope)
    complex_state = torch.cat([product_mean, product_slope], dim=-1).reshape(channels.shape[0], 8, 20)
    return torch.cat([amplitude_state, texture_state, innovation_state, complex_state], dim=-1)


def candidate_tokens(channels: torch.Tensor, config: ModelConfig, analysis: torch.Tensor) -> Dict[str, torch.Tensor]:
    return {
        "nonoverlap_flatten": nonoverlap_tokens(channels, config),
        "causal_lapped_mdct": causal_lapped_tokens(channels, analysis),
        "local_physical_state": local_physical_state_tokens(channels),
    }


@dataclass
class GeometryAccumulator:
    width: int

    def __post_init__(self) -> None:
        self.count = 0
        self.sum = torch.zeros(self.width, dtype=torch.float64)
        self.square = torch.zeros(self.width, dtype=torch.float64)
        self.cross = torch.zeros(self.width, self.width, dtype=torch.float64)
        self.shift_square = torch.zeros(self.width, dtype=torch.float64)

    def update(self, tokens: torch.Tensor, shifted: torch.Tensor) -> None:
        values = tokens.detach().float().reshape(-1, self.width).cpu()
        difference = (shifted.detach().float() - tokens.detach().float()).reshape(-1, self.width).cpu()
        self.count += values.shape[0]
        self.sum += values.sum(dim=0, dtype=torch.float64)
        self.square += values.square().sum(dim=0, dtype=torch.float64)
        self.cross += (values.transpose(0, 1) @ values).double()
        self.shift_square += difference.square().sum(dim=0, dtype=torch.float64)

    def finalize(self) -> Dict[str, object]:
        count = max(self.count, 1)
        mean = self.sum / count
        covariance = self.cross / count - torch.outer(mean, mean)
        variance = (self.square / count - mean.square()).clamp_min(1e-12)
        scale = variance.rsqrt()
        correlation = covariance * scale[:, None] * scale[None, :]
        correlation = 0.5 * (correlation + correlation.transpose(0, 1))
        eigenvalues = torch.linalg.eigvalsh(correlation).clamp_min(0.0)
        positive = eigenvalues[eigenvalues > eigenvalues.max().clamp_min(1e-12) * 1e-8]
        condition = float(eigenvalues.max() / positive.min()) if positive.numel() else float("inf")
        probabilities = eigenvalues / eigenvalues.sum().clamp_min(1e-20)
        entropy = -(probabilities * torch.log(probabilities.clamp_min(1e-20))).sum()
        shift_score = float((self.shift_square / count / variance).mean())
        return {
            "token_width": self.width,
            "token_rows": self.count,
            "standardized_effective_rank": float(torch.exp(entropy)),
            "effective_rank_fraction": float(torch.exp(entropy) / self.width),
            "numerical_rank": int(positive.numel()),
            "standardized_condition_number": condition,
            "one_sample_shift_score": shift_score,
            "feature_mean": mean.float(),
            "feature_std": variance.sqrt().float(),
        }


@dataclass
class VectorMoments:
    width: int

    def __post_init__(self) -> None:
        self.count = 0
        self.sum = torch.zeros(self.width, dtype=torch.float64)
        self.square = torch.zeros(self.width, dtype=torch.float64)

    def update(self, values: torch.Tensor) -> None:
        values = values.detach().float().cpu()
        self.count += values.shape[0]
        self.sum += values.sum(dim=0, dtype=torch.float64)
        self.square += values.square().sum(dim=0, dtype=torch.float64)

    def finalize(self) -> tuple[torch.Tensor, torch.Tensor]:
        mean = self.sum / max(self.count, 1)
        variance = (self.square / max(self.count, 1) - mean.square()).clamp_min(1e-8)
        return mean.float(), variance.sqrt().float()


@dataclass
class RidgeAccumulator:
    input_width: int
    target_width: int

    def __post_init__(self) -> None:
        self.count = 0
        self.sum_x = torch.zeros(self.input_width, dtype=torch.float64)
        self.sum_y = torch.zeros(self.target_width, dtype=torch.float64)
        self.xx = torch.zeros(self.input_width, self.input_width, dtype=torch.float64)
        self.xy = torch.zeros(self.input_width, self.target_width, dtype=torch.float64)

    def update(self, inputs: torch.Tensor, targets: torch.Tensor) -> None:
        inputs = inputs.detach().float().cpu()
        targets = targets.detach().float().cpu()
        self.count += inputs.shape[0]
        self.sum_x += inputs.sum(dim=0, dtype=torch.float64)
        self.sum_y += targets.sum(dim=0, dtype=torch.float64)
        self.xx += (inputs.transpose(0, 1) @ inputs).double()
        self.xy += (inputs.transpose(0, 1) @ targets).double()

    def solve(self, relative_penalty: float) -> Dict[str, torch.Tensor | float]:
        count = max(self.count, 1)
        mean_x = self.sum_x / count
        mean_y = self.sum_y / count
        covariance = self.xx / count - torch.outer(mean_x, mean_x)
        cross = self.xy / count - torch.outer(mean_x, mean_y)
        input_std = covariance.diagonal().clamp_min(1e-12).sqrt()
        standardized_covariance = covariance / torch.outer(input_std, input_std)
        standardized_cross = cross / input_std[:, None]
        penalty = float(relative_penalty)
        weight = torch.linalg.solve(
            standardized_covariance + penalty * torch.eye(self.input_width, dtype=torch.float64),
            standardized_cross,
        )
        return {
            "mean_x": mean_x.float(),
            "mean_y": mean_y.float(),
            "input_std": input_std.float(),
            "weight": weight.float(),
            "ridge_penalty": penalty,
        }


@dataclass
class ProbeMetrics:
    def __post_init__(self) -> None:
        self.count = 0
        self.coefficient_sse = 0.0
        self.amplitude_sse = 0.0
        self.segment_sse = np.zeros(4, dtype=np.float64)
        self.segment_count = np.zeros(4, dtype=np.int64)

    def update(
        self,
        prediction_coefficients: torch.Tensor,
        target_coefficients: torch.Tensor,
        prediction_amplitude: torch.Tensor,
        target_amplitude: torch.Tensor,
    ) -> None:
        coefficient_error = prediction_coefficients - target_coefficients
        amplitude_error = prediction_amplitude - target_amplitude
        self.count += target_amplitude.shape[0]
        self.coefficient_sse += float(coefficient_error.square().sum())
        self.amplitude_sse += float(amplitude_error.square().sum())
        for index, (start, end) in enumerate(((0, 16), (16, 32), (32, 48), (48, 64))):
            self.segment_sse[index] += float(amplitude_error[:, start:end].square().sum())
            self.segment_count[index] += amplitude_error[:, start:end].numel()

    def finalize(self) -> Dict[str, float]:
        result = {
            "coefficient_mse": self.coefficient_sse / max(self.count * 64, 1),
            "amplitude_mse": self.amplitude_sse / max(self.count * 64, 1),
        }
        for index, name in enumerate(("1_16", "17_32", "33_48", "49_64")):
            result[f"amplitude_mse_{name}"] = self.segment_sse[index] / max(self.segment_count[index], 1)
        return result


def _batch_coordinates(batch: Dict[str, torch.Tensor], config: ModelConfig):
    raw = restore_physical(batch["x"], batch["feature_affines"])
    coordinates = robust_iq_coordinates(raw, config)
    channels = temporal_iq_channels(coordinates, config)
    physics = global_iq_features(coordinates, config)
    common = torch.cat([physics, batch["meta"].float()], dim=1)
    return raw, coordinates, channels, common


def _target_coefficients(
    batch: Dict[str, torch.Tensor], raw: torch.Tensor, basis: torch.Tensor, response_scale: float
) -> tuple[torch.Tensor, torch.Tensor]:
    scale = batch["feature_affines"][:, 2, 0:1].float().abs().clamp_min(1e-12)
    offset = batch["feature_affines"][:, 2, 1:2].float()
    target_raw = ((batch["y"].float() - offset) / scale).clamp_min(1e-8)
    anchor = raw[..., 2].mean(dim=1, keepdim=True).clamp_min(1e-7)
    target_log_ratio = torch.log(target_raw / anchor)
    normalized = (target_log_ratio / float(response_scale)).clamp(-0.999999, 0.999999)
    target_direct = float(response_scale) * torch.atanh(normalized)
    coefficients = torch.einsum("bh,hk->bk", target_direct, basis.to(target_direct)) / float(
        basis.shape[0]
    )
    return coefficients, anchor


def _standardize(values: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    return (values.float() - mean.to(values)) / std.to(values).clamp_min(1e-6)


def _projection(width: int, output_width: int, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    signs = torch.randint(0, 2, (width, output_width), generator=generator, dtype=torch.int8)
    return (2.0 * signs.float() - 1.0) / math.sqrt(output_width)


def _aggregate_probe_results(results: Iterable[Dict[str, float]]) -> Dict[str, object]:
    rows = list(results)
    names = rows[0].keys()
    summary = {}
    for name in names:
        values = np.asarray([row[name] for row in rows], dtype=np.float64)
        summary[name] = {"mean": float(values.mean()), "std": float(values.std(ddof=0))}
    return {"sketches": rows, "summary": summary}


def _selection(geometry: Dict[str, Dict[str, object]], probes: Dict[str, Dict[str, object]]) -> Dict[str, object]:
    baseline = probes["nonoverlap_flatten"]["summary"]["amplitude_mse"]
    scores = {name: probes[name]["summary"]["amplitude_mse"]["mean"] for name in CANDIDATE_NAMES}
    best = min(scores, key=scores.get)
    baseline_mean = baseline["mean"]
    relative_gain = (baseline_mean - scores[best]) / baseline_mean
    combined_std = math.sqrt(
        baseline["std"] ** 2 + probes[best]["summary"]["amplitude_mse"]["std"] ** 2
    )
    uncertainty_threshold = 2.0 * combined_std / max(baseline_mean, 1e-12)
    required_gain = max(0.0025, uncertainty_threshold)
    stable = geometry[best]["one_sample_shift_score"] <= 1.05 * geometry["nonoverlap_flatten"]["one_sample_shift_score"]
    selected = best if best != "nonoverlap_flatten" and relative_gain > required_gain and stable else "nonoverlap_flatten"
    return {
        "primary_metric": "validation amplitude MSE reconstructed from rank-matched closed-form ridge probes",
        "minimum_relative_gain": 0.0025,
        "uncertainty_rule": "gain must exceed two combined sketch standard deviations",
        "shift_rule": "candidate shift score must not exceed current patch by more than 5%",
        "raw_best_candidate": best,
        "raw_best_relative_gain": relative_gain,
        "required_relative_gain": required_gain,
        "raw_best_passes_shift_rule": stable,
        "selected_candidate": selected,
        "decision": (
            "replace the current tokenization with the selected candidate"
            if selected != "nonoverlap_flatten"
            else "retain the current non-overlapping tokenization; evidence for replacement is insufficient"
        ),
    }


def main() -> None:
    argument_parser = parser()
    argument_parser.description = "Three read-only V15 tokenization audits; Task5 train/validation only"
    argument_parser.add_argument("--audit-batch-size", type=int, default=256)
    argument_parser.add_argument("--probe-dim", type=int, default=128)
    argument_parser.add_argument("--ridge-relative-penalty", type=float, default=1e-3)
    argument_parser.add_argument("--sketch-seeds", default="2026,2027,2028")
    argument_parser.add_argument(
        "--audit-output",
        type=Path,
        default=project_root() / "method" / "V15" / "audits" / "tokenization_audit.json",
    )
    args = argument_parser.parse_args()
    if args.task != "task5":
        raise ValueError("the pre-registered tokenization audit is fixed to Task5")
    if args.audit_batch_size <= 0 or args.probe_dim != 128:
        raise ValueError("the registered audit uses audit_batch_size > 0 and probe_dim=128")
    sketch_seeds = tuple(int(value) for value in args.sketch_seeds.split(",") if value.strip())
    if sketch_seeds != (2026, 2027, 2028):
        raise ValueError("the registered audit uses sketch seeds 2026,2027,2028")

    args.project_root = str(project_root())
    provider_args = _args(
        args,
        radar_journal_train_ratio=0.6,
        radar_journal_val_ratio=0.1,
        radar_journal_split_seed=2026,
    )
    train_split = _split(provider_args, "train")
    validation_split = _split(provider_args, "val")
    _, train_loader = adapted_loader(train_split, args.audit_batch_size, 2026, False)
    _, validation_loader = adapted_loader(validation_split, args.audit_batch_size, 2026, False)
    config = ModelConfig(llm_path=str(args.llm_path), use_llm=False)
    analysis = mdct_analysis_matrix()
    mdct_error = float((analysis @ analysis.transpose(0, 1) - torch.eye(8)).abs().max())
    basis = stable_multiscale_basis(config.pred_len, 64)

    geometry: Dict[str, GeometryAccumulator] = {}
    flat_moments: Dict[str, VectorMoments] = {}
    common_moments = VectorMoments(74)
    train_samples = 0
    for batch_index, cpu_batch in enumerate(train_loader, start=1):
        batch = {name: value for name, value in cpu_batch.items()}
        raw, _, channels, common = _batch_coordinates(batch, config)
        shifted_raw = torch.cat([raw[:, 1:], raw[:, -1:]], dim=1)
        shifted_coordinates = robust_iq_coordinates(shifted_raw, config)
        shifted_channels = temporal_iq_channels(shifted_coordinates, config)
        candidates = candidate_tokens(channels, config, analysis)
        shifted_candidates = candidate_tokens(shifted_channels, config, analysis)
        if not geometry:
            for name, values in candidates.items():
                geometry[name] = GeometryAccumulator(values.shape[-1])
                flat_moments[name] = VectorMoments(values.shape[1] * values.shape[2])
        for name in CANDIDATE_NAMES:
            geometry[name].update(candidates[name], shifted_candidates[name])
            flat_moments[name].update(candidates[name].reshape(candidates[name].shape[0], -1))
        common_moments.update(common)
        train_samples += channels.shape[0]
        if batch_index % 100 == 0:
            print(f"[audit 1/3] geometry train_batches={batch_index} samples={train_samples}", flush=True)

    geometry_result = {name: accumulator.finalize() for name, accumulator in geometry.items()}
    flat_statistics = {name: flat_moments[name].finalize() for name in CANDIDATE_NAMES}
    common_mean, common_std = common_moments.finalize()
    projections = {
        name: {
            seed: _projection(flat_statistics[name][0].numel(), args.probe_dim, seed)
            for seed in sketch_seeds
        }
        for name in CANDIDATE_NAMES
    }
    ridge_accumulators = {
        name: {seed: RidgeAccumulator(args.probe_dim + 74, 64) for seed in sketch_seeds}
        for name in CANDIDATE_NAMES
    }

    probe_train_samples = 0
    for batch_index, cpu_batch in enumerate(train_loader, start=1):
        batch = {name: value for name, value in cpu_batch.items()}
        raw, _, channels, common = _batch_coordinates(batch, config)
        target_coefficients, _ = _target_coefficients(
            batch, raw, basis, config.texture_log_limit
        )
        common = _standardize(common, common_mean, common_std)
        candidates = candidate_tokens(channels, config, analysis)
        for name in CANDIDATE_NAMES:
            flat = candidates[name].reshape(candidates[name].shape[0], -1)
            mean, std = flat_statistics[name]
            flat = _standardize(flat, mean, std)
            for seed in sketch_seeds:
                sketch = flat @ projections[name][seed]
                ridge_accumulators[name][seed].update(torch.cat([sketch, common], dim=1), target_coefficients)
        probe_train_samples += channels.shape[0]
        if batch_index % 100 == 0:
            print(f"[audit 2/3] ridge train_batches={batch_index} samples={probe_train_samples}", flush=True)

    if probe_train_samples != train_samples:
        raise RuntimeError("the two deterministic train passes observed different sample counts")

    solutions = {
        name: {
            seed: ridge_accumulators[name][seed].solve(args.ridge_relative_penalty)
            for seed in sketch_seeds
        }
        for name in CANDIDATE_NAMES
    }
    validation_metrics = {
        name: {seed: ProbeMetrics() for seed in sketch_seeds} for name in CANDIDATE_NAMES
    }
    validation_samples = 0
    with torch.no_grad():
        for batch_index, cpu_batch in enumerate(validation_loader, start=1):
            batch = {name: value for name, value in cpu_batch.items()}
            raw, _, channels, common = _batch_coordinates(batch, config)
            target_coefficients, anchor = _target_coefficients(
                batch, raw, basis, config.texture_log_limit
            )
            common = _standardize(common, common_mean, common_std)
            candidates = candidate_tokens(channels, config, analysis)
            amplitude_scale = batch["feature_affines"][:, 2, 0:1].float()
            amplitude_offset = batch["feature_affines"][:, 2, 1:2].float()
            for name in CANDIDATE_NAMES:
                flat = candidates[name].reshape(candidates[name].shape[0], -1)
                mean, std = flat_statistics[name]
                flat = _standardize(flat, mean, std)
                for seed in sketch_seeds:
                    sketch = flat @ projections[name][seed]
                    probe_input = torch.cat([sketch, common], dim=1)
                    solution = solutions[name][seed]
                    coefficients = solution["mean_y"] + (
                        probe_input - solution["mean_x"]
                    ) / solution["input_std"].clamp_min(1e-6) @ solution["weight"]
                    direct = torch.einsum("hk,bk->bh", basis, coefficients)
                    limit = float(config.texture_log_limit)
                    forecast_log = limit * torch.tanh(direct / limit)
                    raw_prediction = anchor * torch.exp(forecast_log)
                    prediction = raw_prediction * amplitude_scale + amplitude_offset
                    validation_metrics[name][seed].update(
                        coefficients, target_coefficients, prediction, batch["y"].float()
                    )
            validation_samples += channels.shape[0]
            if batch_index % 100 == 0:
                print(
                    f"[audit 3/3] validation batches={batch_index} samples={validation_samples}",
                    flush=True,
                )

    probe_results = {
        name: _aggregate_probe_results(
            validation_metrics[name][seed].finalize() for seed in sketch_seeds
        )
        for name in CANDIDATE_NAMES
    }
    public_geometry = {
        name: {key: value for key, value in values.items() if not key.startswith("feature_")}
        for name, values in geometry_result.items()
    }
    report = {
        "audit_contract": {
            "neural_training": False,
            "optimizer_created": False,
            "backpropagation": False,
            "probe": "closed-form ridge on train only",
            "probe_input_scaling": "train-only coordinate standardization after fixed random sketch",
            "selection_split": "validation only",
            "test_split_constructed_or_read": False,
            "train_samples": train_samples,
            "validation_samples": validation_samples,
            "probe_dim": args.probe_dim,
            "sketch_seeds": list(sketch_seeds),
            "ridge_relative_penalty": args.ridge_relative_penalty,
        },
        "candidate_definitions": {
            "nonoverlap_flatten": "current 8 non-overlapping 8-point blocks",
            "causal_lapped_mdct": "16-point causal windows, hop 8, fixed sine-window MDCT, 8 coefficients",
            "local_physical_state": (
                "amplitude orthogonal moments/MAD, texture endpoint/slope, innovation mean/RMS/MAD, "
                "complex-product mean/slope"
            ),
        },
        "mdct_row_orthogonality_max_abs_error": mdct_error,
        "geometry_and_shift": public_geometry,
        "predictive_sufficiency": probe_results,
    }
    report["selection"] = _selection(public_geometry, probe_results)
    write_json(args.audit_output, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

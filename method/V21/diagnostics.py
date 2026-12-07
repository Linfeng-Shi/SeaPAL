from __future__ import annotations

import math
from typing import Dict, Mapping

import torch
import torch.nn.functional as F


FAMILY_NAMES = (
    "temporal_amplitude",
    "temporal_texture",
    "temporal_innovation",
    "temporal_complex_correlation",
    "global_amplitude",
    "global_complex_correlation",
    "global_doppler",
    "global_texture",
    "metadata",
    "forecast_query",
)


def _matrix(values: torch.Tensor, maximum_rows: int = 256) -> torch.Tensor:
    matrix = values.detach().float().reshape(-1, values.shape[-1])
    if matrix.shape[0] > maximum_rows:
        indices = torch.linspace(0, matrix.shape[0] - 1, maximum_rows, device=matrix.device).long()
        matrix = matrix.index_select(0, indices)
    return matrix


def effective_rank(values: torch.Tensor) -> float:
    matrix = _matrix(values)
    matrix = matrix - matrix.mean(dim=0, keepdim=True)
    singular = torch.linalg.svdvals(matrix)
    energy = singular.square()
    total = energy.sum()
    if float(total) <= 1e-20:
        return 0.0
    probabilities = energy / total
    entropy = -(probabilities * torch.log(probabilities.clamp_min(1e-20))).sum()
    return float(torch.exp(entropy).cpu())


def cosine_statistics(values: torch.Tensor) -> Dict[str, float]:
    matrix = F.normalize(_matrix(values), dim=-1)
    gram = matrix @ matrix.transpose(0, 1)
    mask = ~torch.eye(gram.shape[0], device=gram.device, dtype=torch.bool)
    if not bool(mask.any()):
        return {"mean": 0.0, "absolute_mean": 0.0, "rms": 0.0}
    off_diagonal = gram[mask]
    return {
        "mean": float(off_diagonal.mean().cpu()),
        "absolute_mean": float(off_diagonal.abs().mean().cpu()),
        "rms": float(off_diagonal.square().mean().sqrt().cpu()),
    }


def off_diagonal_cosine(values: torch.Tensor) -> float:
    return cosine_statistics(values)["mean"]


def representation_statistics(values: torch.Tensor) -> Dict[str, float]:
    flat = _matrix(values)
    norms = flat.norm(dim=-1)
    cosine = cosine_statistics(flat)
    return {
        "rows": float(values.detach().reshape(-1, values.shape[-1]).shape[0]),
        "sampled_rows": float(flat.shape[0]),
        "width": float(flat.shape[1]),
        "norm_mean": float(norms.mean().cpu()),
        "norm_std": float(norms.std(unbiased=False).cpu()),
        "off_diagonal_cosine": cosine["mean"],
        "off_diagonal_absolute_cosine": cosine["absolute_mean"],
        "off_diagonal_cosine_rms": cosine["rms"],
        "effective_rank": effective_rank(flat),
        "rank_upper_bound": float(max(min(flat.shape[0] - 1, flat.shape[1]), 0)),
    }


def family_representation_statistics(
    values: torch.Tensor, family_ids: torch.Tensor
) -> Dict[str, Dict[str, float]]:
    result: Dict[str, Dict[str, float]] = {}
    for family, name in enumerate(FAMILY_NAMES):
        mask = family_ids == family
        if bool(mask.any()):
            result[name] = representation_statistics(values[:, mask])
    return result


def orthogonality_error(basis: torch.Tensor) -> float:
    basis = basis.detach().float()
    gram = basis @ basis.transpose(0, 1)
    identity = torch.eye(gram.shape[0], device=gram.device, dtype=gram.dtype)
    return float((gram - identity).abs().max().cpu())


def cross_subspace_error(left: torch.Tensor, right: torch.Tensor) -> float:
    left = F.normalize(left.detach().float(), dim=-1)
    right = F.normalize(right.detach().float(), dim=-1)
    return float((left @ right.transpose(0, 1)).abs().max().cpu())


def basis_projection_mse(target: torch.Tensor, basis: torch.Tensor) -> torch.Tensor:
    basis = basis.to(device=target.device, dtype=target.dtype)
    coefficients = torch.einsum("bh,hk->bk", target, basis) / float(basis.shape[0])
    projection = torch.einsum("hk,bk->bh", basis, coefficients)
    return (target - projection).square().mean()


def assert_finite_statistics(statistics: Mapping[str, object]) -> None:
    invalid: Dict[str, float] = {}

    def visit(prefix: str, value: object) -> None:
        if isinstance(value, Mapping):
            for name, child in value.items():
                visit(f"{prefix}.{name}" if prefix else str(name), child)
        elif isinstance(value, (float, int)) and not math.isfinite(float(value)):
            invalid[prefix] = float(value)

    visit("", statistics)
    if invalid:
        raise ValueError(f"non-finite representation statistics: {invalid}")


@torch.no_grad()
def training_representation_snapshot(
    model: torch.nn.Module,
    batch: Mapping[str, torch.Tensor],
    epoch: int,
) -> Dict[str, object]:
    """Collect a deterministic, diagnostic-only snapshot from historical training inputs."""
    was_training = model.training
    model.eval()
    handles = []
    captures: Dict[str, torch.Tensor] = {}
    try:
        coordinates, physics, channels, patches = model.physical_inputs(
            batch["x"], batch["feature_affines"]
        )
        numeric = model.llm._numeric_tokens(patches, physics, batch["meta"].float())
        programmed = model.llm.programmed_tokens(patches, physics, batch["meta"].float())
        family_ids = model.llm.family_ids.to(numeric.device)

        if model.llm.use_llm:
            layer_count = len(model.llm.backbone.h)
            selected = sorted(
                {
                    0,
                    max(layer_count // 3 - 1, 0),
                    max(2 * layer_count // 3 - 1, 0),
                    layer_count - 1,
                }
            )

            def capture(name: str):
                def hook(_module, _inputs, output):
                    hidden = output[0] if isinstance(output, tuple) else output
                    captures[name] = hidden[:, -programmed.shape[1] :].detach()

                return hook

            for index in selected:
                handles.append(
                    model.llm.backbone.h[index].register_forward_hook(
                        capture(f"gpt_layer_{index + 1}")
                    )
                )

        output = model(
            batch["x"],
            batch["meta"].float(),
            batch["feature_affines"],
            sample_indices=batch["sample_index"],
        )
        query_count = int(model.config.query_count)
        report: Dict[str, object] = {
            "epoch": int(epoch),
            "audit_only": True,
            "gradient_enabled": False,
            "selection_role": "diagnostic only; excluded from loss, early stopping, and checkpoint selection",
            "data_scope": "fixed deterministic training inputs only; no validation or test data",
            "batch_size": int(batch["x"].shape[0]),
            "sample_indices": [int(value) for value in batch["sample_index"].detach().cpu().tolist()],
            "numeric_tokens": representation_statistics(numeric),
            "numeric_by_family": family_representation_statistics(numeric, family_ids),
            "programmed_tokens": representation_statistics(programmed),
            "programmed_by_family": family_representation_statistics(programmed[:, :-query_count], family_ids[:-query_count]),
            "programmed_forecast_query": representation_statistics(programmed[:, -query_count:]),
            "query_states": representation_statistics(
                output["query_states"].flatten(0, 1)
            ),
            "concatenated_query_state": representation_statistics(
                output["concatenated_query_state"]
            ),
            "forecast_coefficients": representation_statistics(output["forecast_coefficients"]),
            "retrieved_exemplars": {
                "active": float(output["exemplar_prompt_active"].cpu()),
                "distance_mean": float(output["exemplar_retrieval_distance_mean"].cpu()),
                "distance_max": float(output["exemplar_retrieval_distance_max"].cpu()),
                "examples_per_query": int(model.config.exemplar_count),
                "bank_size": int(model.config.exemplar_bank_size),
            },
            "parameter_efficient_adaptation": {
                "condition_adapter_update_rms": float(
                    output["condition_adapter_update_rms"].cpu()
                ),
                "soft_prompt_delta_rms": float(output["soft_prompt_delta_rms"].cpu()),
                "gpt2_trainable_parameters": int(
                    sum(
                        parameter.numel()
                        for parameter in model.llm.backbone.parameters()
                        if parameter.requires_grad
                    )
                    if model.llm.use_llm
                    else 0
                ),
            },
            "layers": {
                name: {
                    "all_tokens": representation_statistics(value),
                    "query_state": representation_statistics(value[:, -query_count:]),
                    "by_family": family_representation_statistics(value[:, :-query_count], family_ids[:-query_count]),
                }
                for name, value in captures.items()
            },
        }

        direct = output["forecast_direct"].float()
        response = output["forecast_log_correction"].float()
        scale = float(model.config.texture_log_limit)
        normalized_direct = direct / scale
        shrinkage = float(output["forecast_shrinkage"].cpu())
        derivative = shrinkage * (1.0 - torch.tanh(normalized_direct).square())
        arithmetic_anchor = coordinates["amplitude"].mean(dim=1, keepdim=True)
        robust_anchor = output["history_anchor_raw"].float()
        report["forecast_response"] = {
            "mapping": "shrinkage * limit * tanh(direct / limit); bounded and monotone",
            "shrinkage": shrinkage,
            "direct_abs_max": float(direct.abs().max().cpu()),
            "direct_abs_q95": float(torch.quantile(direct.abs(), 0.95).cpu()),
            "log_response_abs_max": float(response.abs().max().cpu()),
            "log_response_rms": float(response.square().mean().sqrt().cpu()),
            "derivative_min": float(derivative.min().cpu()),
            "derivative_mean": float(derivative.mean().cpu()),
        }
        report["history_anchor"] = {
            "estimator": "arithmetic mean of the 64 historical amplitudes",
            "robust_mean": float(robust_anchor.mean().cpu()),
            "arithmetic_mean": float(arithmetic_anchor.mean().cpu()),
            "robust_to_arithmetic_ratio_mean": float(
                (robust_anchor / arithmetic_anchor.clamp_min(1e-8)).mean().cpu()
            ),
        }
        if "speckle_amplitude_ratio" in output:
            speckle_ratio = output["speckle_amplitude_ratio"].float()
            report["conditional_speckle"] = {
                "estimator": "historical-only shrunk Hermitian Toeplitz Wiener conditional moments",
                "trainable_parameters": 0,
                "predictable_power_fraction_1_16": float(
                    output["speckle_predictable_power_fraction"][:, :16].mean().cpu()
                ),
                "predictable_power_fraction_17_64": float(
                    output["speckle_predictable_power_fraction"][:, 16:].mean().cpu()
                ),
                "ratio_rms_from_one": float((speckle_ratio - 1.0).square().mean().sqrt().cpu()),
                "terminal_ratio_abs_error": float((speckle_ratio[:, -1] - 1.0).abs().mean().cpu()),
            }

        if model.llm.use_llm:
            normalized, coordinates, scaled_coefficients = model.llm.reprogramming.coordinate_state(numeric)
            per_dimension_std = scaled_coefficients.float().reshape(-1, scaled_coefficients.shape[-1]).std(
                dim=0, unbiased=False
            )
            report["reprogramming_coefficients"] = {
                "normalized_input": representation_statistics(normalized),
                "coordinates": representation_statistics(coordinates),
                "scaled": representation_statistics(scaled_coefficients),
                "scaled_by_family": family_representation_statistics(
                    scaled_coefficients, family_ids
                ),
                "mapping": "full-rank orthogonal coordinates; no saturating nonlinearity",
                "dimension_std_min": float(per_dimension_std.min().cpu()),
                "dimension_std_mean": float(per_dimension_std.mean().cpu()),
                "dimension_std_max": float(per_dimension_std.max().cpu()),
            }
            report["fixed_geometry"] = {
                "residual_row_orthogonality_max_abs_error": orthogonality_error(
                    model.llm.residual_basis
                ),
                "residual_to_anchor_span_max_abs_cosine": cross_subspace_error(
                    model.llm.residual_basis, model.llm.anchor_span_basis
                ),
                "residual_to_semantic_anchor_max_abs_cosine": cross_subspace_error(
                    model.llm.residual_basis, model.llm.semantic_anchors
                ),
                "semantic_anchor_norm_mean": float(model.llm.semantic_anchors.norm(dim=1).mean().cpu()),
                "semantic_anchor_norm_std": float(
                    model.llm.semantic_anchors.norm(dim=1).std(unbiased=False).cpu()
                ),
                "coordinate_map_orthogonality_max_abs_error": orthogonality_error(
                    model.llm.reprogramming.codes.weight
                ),
            }
        assert_finite_statistics(report)
        return report
    finally:
        for handle in handles:
            handle.remove()
        model.train(was_training)

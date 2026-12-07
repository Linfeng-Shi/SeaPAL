from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import torch
import torch.nn.functional as F


@dataclass
class LossOutput:
    primary: torch.Tensor
    metrics: Dict[str, torch.Tensor]


def rician_amplitude_nll(
    outputs: Dict[str, torch.Tensor], target_amplitude: torch.Tensor
) -> torch.Tensor:
    """Dimensionless diagnostic NLL from the existing amplitude label only."""
    provider_scale = outputs["provider_amplitude_scale"].float().clamp_min(1e-12)
    provider_offset = outputs["provider_amplitude_offset"].float()
    target_raw = ((target_amplitude.float() - provider_offset) / provider_scale).clamp_min(1e-8)
    anchor = outputs["history_anchor_raw"].float().clamp_min(1e-8)
    amplitude = target_raw / anchor
    nu = outputs["rice_nu_relative_to_anchor"].float().clamp_min(0.0)
    sigma = outputs["rice_sigma_relative_to_anchor"].float().clamp_min(1e-7)
    sigma_square = sigma.square()
    argument = amplitude * nu / sigma_square
    log_i0 = torch.log(torch.special.i0e(argument).clamp_min(1e-30)) + argument.abs()
    nll = (
        2.0 * torch.log(sigma)
        - torch.log(amplitude)
        + (amplitude.square() + nu.square()) / (2.0 * sigma_square)
        - log_i0
    )
    return nll.mean()


def group_balanced_mean(
    values: torch.Tensor,
    groups: torch.Tensor | None,
    sample_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    if sample_weights is not None:
        sample_weights = sample_weights.reshape(-1).to(device=values.device, dtype=values.dtype)
        if sample_weights.numel() != values.numel():
            raise ValueError("one precomputed group weight is required for every forecast window")
        return (values * sample_weights).mean()
    if groups is None:
        return values.mean()
    groups = groups.reshape(-1).to(device=values.device)
    if groups.numel() != values.numel():
        raise ValueError("one source group is required for every forecast window")
    _, inverse = torch.unique(groups, sorted=False, return_inverse=True)
    group_sum = values.new_zeros(int(inverse.max().item()) + 1)
    group_count = values.new_zeros(group_sum.shape)
    group_sum.scatter_add_(0, inverse, values)
    group_count.scatter_add_(0, inverse, torch.ones_like(values))
    return (group_sum / group_count.clamp_min(1.0)).mean()


def forecast_objective(
    outputs: Dict[str, torch.Tensor],
    target_amplitude: torch.Tensor,
    groups: torch.Tensor | None = None,
    sample_weights: torch.Tensor | None = None,
    coefficient_weight: float = 5e-4,
    adapter_regularization_weight: float = 1e-4,
) -> LossOutput:
    prediction = outputs["prediction_dataset"].float()
    target = target_amplitude.float()
    sample_mse = (prediction - target).square().mean(dim=1)
    amplitude_mse = sample_mse.mean()
    balanced_amplitude_mse = group_balanced_mean(sample_mse, groups, sample_weights)

    provider_scale = outputs["provider_amplitude_scale"].float().clamp_min(1e-12)
    provider_offset = outputs["provider_amplitude_offset"].float()
    target_raw = ((target - provider_offset) / provider_scale).clamp_min(1e-8)
    anchor = outputs["history_anchor_raw"].float().clamp_min(1e-8)
    bound = outputs["forecast_log_bound"].float()
    target_log = torch.log(target_raw / anchor).clamp(min=-bound, max=bound)
    prediction_log = outputs["forecast_log_correction"].float()
    basis = outputs["forecast_basis"].float()
    target_coefficients = torch.einsum("bh,hk->bk", target_log, basis) / float(basis.shape[0])
    prediction_coefficients = torch.einsum("bh,hk->bk", prediction_log, basis) / float(basis.shape[0])
    center = outputs["target_coefficient_center"].float().unsqueeze(0)
    scale = outputs["target_coefficient_scale"].float().unsqueeze(0).clamp_min(1e-8)
    coefficient_loss = F.smooth_l1_loss(
        (prediction_coefficients - center) / scale,
        (target_coefficients - center) / scale,
    )
    adapter_regularization = outputs["adapter_regularization"].float()
    objective = (
        balanced_amplitude_mse
        + float(coefficient_weight) * coefficient_loss
        + float(adapter_regularization_weight) * adapter_regularization
    )
    metrics: Dict[str, torch.Tensor] = {
        "loss_amplitude_mse": amplitude_mse.detach(),
        "loss_group_balanced_amplitude_mse": balanced_amplitude_mse.detach(),
        "loss_train_whitened_coefficient_huber": coefficient_loss.detach(),
        "loss_adapter_regularization": adapter_regularization.detach(),
        "loss_total": objective.detach(),
        "forecast_log_rms": outputs["forecast_log_correction"].float().square().mean().sqrt().detach(),
        "forecast_shrinkage": outputs.get("forecast_shrinkage", torch.ones((), device=prediction.device)).float().detach(),
        "soft_prompt_delta_rms": outputs["soft_prompt_delta_rms"].float().detach(),
        "condition_adapter_update_rms": outputs["condition_adapter_update_rms"].float().detach(),
        "exemplar_retrieval_distance_mean": outputs["exemplar_retrieval_distance_mean"].float().detach(),
        "exemplar_retrieval_distance_max": outputs["exemplar_retrieval_distance_max"].float().detach(),
        "exemplar_prompt_active": outputs["exemplar_prompt_active"].float().detach(),
        "future_window_mean_mse": (
            prediction.mean(dim=1) - target.mean(dim=1)
        ).square().mean().detach(),
    }
    if "speckle_amplitude_ratio" in outputs:
        with torch.no_grad():
            rice_nll = rician_amplitude_nll(outputs, target)
            speckle_ratio = outputs["speckle_amplitude_ratio"].float()
            predictable_power = outputs["speckle_predictable_power_fraction"].float()
        metrics.update(
            {
                "diagnostic_rice_amplitude_nll": rice_nll.detach(),
                "speckle_ratio_rms": (speckle_ratio - 1.0).square().mean().sqrt().detach(),
                "speckle_ratio_terminal_abs_error": (speckle_ratio[:, -1] - 1.0).abs().mean().detach(),
                "speckle_predictable_power_fraction_1_16": predictable_power[:, :16].mean().detach(),
                "speckle_predictable_power_fraction_1_64": predictable_power[:, :64].mean().detach(),
                "speckle_predictable_power_fraction_17_64": predictable_power[:, 16:].mean().detach(),
            }
        )
    for name, start, end in (
        ("mse_1_16", 0, 16),
        ("mse_17_32", 16, 32),
        ("mse_33_48", 32, 48),
        ("mse_49_64", 48, 64),
    ):
        metrics[name] = (prediction[:, start:end] - target[:, start:end]).square().mean().detach()
    return LossOutput(primary=objective, metrics=metrics)

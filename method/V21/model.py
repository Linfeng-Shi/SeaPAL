from __future__ import annotations

import math
from pathlib import Path
from typing import Dict

import torch
import torch.nn as nn
from torch.nn.utils.parametrizations import orthogonal
from transformers import GPT2Model, GPT2Tokenizer

try:
    from .config import ModelConfig
except ImportError:
    from config import ModelConfig


PHYSICS_PROMPT = (
    "Sea-clutter conditional forecast: use range-bin and sea-state metadata; compare similar demonstrations; "
    "model amplitude distribution, complex-lag correlation, Doppler spectrum, texture, innovation, and anchor "
    "dynamics; forecast amplitude."
)

EXAMPLE_HISTORY_PROMPT = (
    "Demonstration history fields in order: five global physical families, metadata, then eight temporal blocks; "
    "the fields describe amplitude distribution and ACF, complex-lag correlation, Doppler spectrum, "
    "multiscale texture and innovation, and anchor dynamics:"
)
EXAMPLE_OUTCOME_PROMPT = (
    "Demonstration outcome: six future log-amplitude modes in order: level, trend, decay-8, decay-32, "
    "decay-128, decay-512:"
)
QUERY_PROMPT = (
    "Current query: use the same numeric field order and condition the six-mode future amplitude forecast "
    "on the current metadata and history:"
)

SOURCE_PROTOTYPE_TEXT = (
    "increase decrease stable rising falling low high mean variance energy power texture speckle coherent incoherent "
    "short long smooth impulsive periodic broadband narrowband positive negative real imaginary correlation lag "
    "spectrum doppler sea clutter wave range wind state amplitude probability conditional future history residual "
    "trend scale distribution magnitude phase frequency temporal global local metadata forecast"
)

FAMILY_ANCHOR_TEXTS = (
    "amplitude magnitude level",
    "multiscale power texture",
    "innovation residual change",
    "complex phase correlation coherent",
    "global amplitude distribution",
    "global complex correlation",
    "doppler spectrum frequency",
    "global texture trend",
    "sea state range wind condition metadata",
    "conditional future amplitude forecast",
)

I_INDEX = 0
Q_INDEX = 1
AMPLITUDE_INDEX = 2


def restore_physical(value: torch.Tensor, affines: torch.Tensor) -> torch.Tensor:
    scale = affines[:, None, :, 0].float()
    offset = affines[:, None, :, 1].float()
    return (value.float() - offset) / scale.abs().clamp_min(1e-12)


def provider_amplitude(amplitude: torch.Tensor, affines: torch.Tensor) -> torch.Tensor:
    scale = affines[:, AMPLITUDE_INDEX, 0:1].float()
    offset = affines[:, AMPLITUDE_INDEX, 1:2].float()
    return amplitude.float() * scale + offset


def rice_mean(nu: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    """Rician mean with an asymptotic branch for strongly coherent states."""
    sigma = sigma.clamp_min(1e-7)
    nu = nu.clamp_min(0.0)
    x = nu.square() / (4.0 * sigma.square())
    exact_x = x.clamp_max(50.0)
    factor = (1.0 + 2.0 * exact_x) * torch.special.i0e(exact_x) + (
        2.0 * exact_x * torch.special.i1e(exact_x)
    )
    exact = sigma * math.sqrt(math.pi / 2.0) * factor
    asymptotic = nu + sigma.square() / (2.0 * nu.clamp_min(1e-7))
    return torch.where(x <= 50.0, exact, asymptotic)


@torch.no_grad()
def conditional_speckle_moments(
    coordinates: Dict[str, torch.Tensor],
    pred_len: int,
    shrinkage: float,
    texture_scale: int,
) -> Dict[str, torch.Tensor]:
    """Historical-only Wiener moments from a shrunk Hermitian Toeplitz covariance."""
    if not 0.0 < shrinkage < 1.0:
        raise ValueError("Wiener covariance shrinkage must lie in (0, 1)")
    texture = _causal_ema(coordinates["power"], texture_scale).clamp_min(1e-7)
    speckle = coordinates["z"] / torch.sqrt(texture)
    center = speckle.mean(dim=1, keepdim=True)
    centered = speckle - center
    history_length = centered.shape[1]
    autocovariance = []
    for lag in range(history_length):
        covariance = (
            centered[:, lag:] * centered[:, : history_length - lag].conj()
        ).sum(dim=1) / float(history_length)
        autocovariance.append(covariance)
    autocovariance = torch.stack(autocovariance, dim=1)
    autocovariance[:, 0] = autocovariance[:, 0].real.clamp_min(1e-7)
    autocovariance[:, 1:] = (1.0 - float(shrinkage)) * autocovariance[:, 1:]

    indices = torch.arange(history_length, device=centered.device)
    offsets = indices[:, None] - indices[None, :]
    absolute_offsets = offsets.abs()
    covariance = autocovariance[:, absolute_offsets]
    covariance = torch.where(offsets[None] >= 0, covariance, covariance.conj())
    variance0 = autocovariance[:, 0].real
    identity = torch.eye(history_length, device=centered.device, dtype=centered.dtype)
    covariance = covariance + 1e-5 * variance0[:, None, None] * identity[None]

    predictable_horizon = min(pred_len, history_length - 1)
    future = torch.arange(1, predictable_horizon + 1, device=centered.device)[:, None]
    history_times = torch.arange(-(history_length - 1), 1, device=centered.device)[None, :]
    cross_lags = future - history_times
    valid = cross_lags < history_length
    cross_covariance = autocovariance[:, cross_lags.clamp_max(history_length - 1)]
    cross_covariance = cross_covariance * valid[None]

    history_solution = torch.linalg.solve(covariance, centered.unsqueeze(-1)).squeeze(-1)
    predictable_mean = torch.einsum("bhn,bn->bh", cross_covariance, history_solution)
    covariance_solution = torch.linalg.solve(
        covariance, cross_covariance.conj().transpose(1, 2)
    )
    explained_variance = torch.einsum(
        "bhn,bnh->bh", cross_covariance, covariance_solution
    ).real
    predictable_variance = (variance0[:, None] - explained_variance).clamp_min(1e-7)

    mean = center.expand(-1, pred_len).clone()
    variance = variance0[:, None].expand(-1, pred_len).clone()
    mean[:, :predictable_horizon] += predictable_mean
    variance[:, :predictable_horizon] = predictable_variance
    stationary_variance = variance0
    stationary_mean = center[:, 0]
    baseline = rice_mean(stationary_mean.abs(), torch.sqrt(0.5 * stationary_variance))
    conditional_amplitude = rice_mean(mean.abs(), torch.sqrt(0.5 * variance))
    ratio = conditional_amplitude / baseline[:, None].clamp_min(1e-7)
    return {
        "mean": mean,
        "variance": variance,
        "stationary_mean": stationary_mean,
        "stationary_variance": stationary_variance,
        "baseline_amplitude": baseline,
        "amplitude_ratio": ratio,
        "autocovariance": autocovariance,
        "predictable_power_fraction": (
            (mean - stationary_mean[:, None]).abs().square()
            / stationary_variance[:, None].clamp_min(1e-7)
        ),
    }


def _causal_ema(values: torch.Tensor, scale: int) -> torch.Tensor:
    alpha = 1.0 - math.exp(math.log(0.5) / float(scale))
    state = values[:, 0]
    result = [state]
    for index in range(1, values.shape[1]):
        state = alpha * values[:, index] + (1.0 - alpha) * state
        result.append(state)
    return torch.stack(result, dim=1)


def _slope(values: torch.Tensor) -> torch.Tensor:
    time = torch.linspace(-1.0, 1.0, values.shape[1], device=values.device, dtype=values.dtype)
    centered = values - values.mean(dim=1, keepdim=True)
    return (centered * time).sum(dim=1) / time.square().sum().clamp_min(1e-8)


def _real_correlation(values: torch.Tensor, lag: int) -> torch.Tensor:
    left = values[:, :-lag]
    right = values[:, lag:]
    left = left - left.mean(dim=1, keepdim=True)
    right = right - right.mean(dim=1, keepdim=True)
    denominator = left.std(dim=1, unbiased=False) * right.std(dim=1, unbiased=False)
    return ((left * right).mean(dim=1) / denominator.clamp_min(1e-6)).clamp(-1.0, 1.0)


def _complex_correlation(values: torch.Tensor, lag: int) -> torch.Tensor:
    centered = values - values.mean(dim=1, keepdim=True)
    power = centered.abs().square().mean(dim=1).clamp_min(1e-7)
    return (centered[:, lag:] * centered[:, :-lag].conj()).mean(dim=1) / power


def robust_iq_coordinates(raw: torch.Tensor, config: ModelConfig) -> Dict[str, torch.Tensor]:
    i = raw[..., I_INDEX]
    q = raw[..., Q_INDEX]
    amplitude = raw[..., AMPLITUDE_INDEX].clamp_min(1e-8)
    amplitude_scale = torch.quantile(amplitude, 0.50, dim=1, keepdim=True).clamp_min(1e-7)
    z = torch.complex(i / amplitude_scale, q / amplitude_scale)
    power = z.abs().square().clamp_min(1e-10)
    power_scale = torch.quantile(power, 0.50, dim=1, keepdim=True).clamp_min(1e-8)
    log_power = torch.log(power / power_scale)
    log_amplitude = torch.log(amplitude / amplitude_scale)
    center = torch.quantile(log_amplitude, 0.50, dim=1, keepdim=True)
    mad = 1.4826 * torch.quantile((log_amplitude - center).abs(), 0.50, dim=1, keepdim=True)
    standardized_log_amplitude = ((log_amplitude - center) / mad.clamp_min(0.05)).clamp(-12.0, 12.0)
    textures = torch.stack(
        [torch.log(_causal_ema(power, scale) / power_scale) for scale in config.texture_scales], dim=-1
    )
    measured_amplitude = torch.sqrt(i.square() + q.square()).clamp_min(1e-8)
    return {
        "i": i,
        "q": q,
        "amplitude": amplitude,
        "amplitude_scale": amplitude_scale,
        "z": z,
        "power": power,
        "log_power": log_power,
        "standardized_log_amplitude": standardized_log_amplitude,
        "textures": textures,
        "amplitude_consistency": (measured_amplitude - amplitude).abs() / amplitude,
    }


def _doppler_features(z: torch.Tensor) -> list[torch.Tensor]:
    centered = z - z.mean(dim=1, keepdim=True)
    spectrum = torch.fft.fft(centered, dim=1).abs().square()
    spectrum = spectrum / spectrum.sum(dim=1, keepdim=True).clamp_min(1e-8)
    frequency = torch.fft.fftfreq(z.shape[1], device=z.device, dtype=spectrum.dtype)
    centroid = (spectrum * frequency).sum(dim=1)
    bandwidth = torch.sqrt(
        (spectrum * (frequency.unsqueeze(0) - centroid.unsqueeze(1)).square()).sum(dim=1).clamp_min(0.0)
    )
    entropy = -(spectrum * torch.log(spectrum.clamp_min(1e-8))).sum(dim=1) / math.log(z.shape[1])
    flatness = torch.exp(torch.log(spectrum.clamp_min(1e-8)).mean(dim=1)) / spectrum.mean(dim=1).clamp_min(1e-8)
    order = torch.argsort(frequency)
    ordered = spectrum[:, order]
    bands = list(torch.chunk(ordered, 4, dim=1))
    return [centroid, bandwidth, entropy, flatness, *[band.sum(dim=1) for band in bands]]


def global_iq_features(coordinates: Dict[str, torch.Tensor], config: ModelConfig) -> torch.Tensor:
    amplitude = coordinates["amplitude"] / coordinates["amplitude_scale"]
    x = coordinates["standardized_log_amplitude"]
    amplitude_features = [
        amplitude.mean(dim=1),
        amplitude.std(dim=1, unbiased=False),
        x.std(dim=1, unbiased=False),
        *[torch.quantile(x, quantile, dim=1) for quantile in (0.10, 0.25, 0.50, 0.75, 0.90)],
    ]
    amplitude_acf = [_real_correlation(x, lag) for lag in config.complex_lags]
    complex_features = []
    for lag in config.complex_lags:
        value = _complex_correlation(coordinates["z"], lag)
        complex_features.extend([value.real, value.imag, value.abs()])
    texture_features = []
    for index in range(len(config.texture_scales)):
        texture = coordinates["textures"][..., index]
        innovation = coordinates["log_power"] - texture
        texture_features.extend(
            [
                texture[:, -1],
                texture.mean(dim=1),
                _slope(texture),
                innovation.std(dim=1, unbiased=False),
            ]
        )
    result = torch.stack(
        [*amplitude_features, *amplitude_acf, *complex_features, *_doppler_features(coordinates["z"]), *texture_features],
        dim=1,
    )
    if result.shape[1] != 60:
        raise RuntimeError(f"global I/Q feature dimension changed to {result.shape[1]}")
    return result.float()


def anchor_dynamics_features(coordinates: Dict[str, torch.Tensor]) -> torch.Tensor:
    """Scale-invariant history statistics aligned with future-window mean prediction."""
    amplitude = coordinates["amplitude"].clamp_min(1e-8)
    anchor = amplitude.mean(dim=1).clamp_min(1e-8)
    ratios = [
        torch.log(amplitude[:, -width:].mean(dim=1).clamp_min(1e-8) / anchor)
        for width in (4, 8, 16, 32)
    ]
    first_half = torch.log(amplitude[:, :32].mean(dim=1).clamp_min(1e-8) / anchor)
    last_value = torch.log(amplitude[:, -1] / anchor)
    normalized_slope = _slope(amplitude) / anchor
    coefficient_of_variation = amplitude.std(dim=1, unbiased=False) / anchor
    return torch.stack(
        [*ratios, first_half, last_value, normalized_slope, coefficient_of_variation], dim=1
    ).float().clamp(-6.0, 6.0)


def temporal_iq_channels(coordinates: Dict[str, torch.Tensor], config: ModelConfig) -> torch.Tensor:
    channels = [coordinates["standardized_log_amplitude"].unsqueeze(-1), coordinates["textures"]]
    innovations = coordinates["log_power"].unsqueeze(-1) - coordinates["textures"]
    channels.append(innovations)
    normalizer = coordinates["power"].mean(dim=1, keepdim=True).clamp_min(1e-7)
    products = []
    for lag in (1, 2, 4, 8):
        value = coordinates["z"][:, lag:] * coordinates["z"][:, :-lag].conj() / normalizer
        value = torch.cat([torch.zeros_like(value[:, :lag]), value], dim=1)
        products.extend([value.real.unsqueeze(-1), value.imag.unsqueeze(-1), value.abs().unsqueeze(-1)])
    result = torch.cat([*channels, *products], dim=-1)
    if result.shape[-1] != config.time_channel_dim:
        raise RuntimeError(f"temporal I/Q channel dimension changed to {result.shape[-1]}")
    return result.float().clamp(-20.0, 20.0)


def patch_iq_features(channels: torch.Tensor, config: ModelConfig) -> torch.Tensor:
    batch, length, width = channels.shape
    if length != config.context_len or width != config.time_channel_dim:
        raise ValueError("unexpected temporal channel shape")
    patch_count = length // config.patch_len
    return channels.reshape(batch, patch_count, config.patch_len, width)


def interpretable_forecast_basis(pred_len: int) -> torch.Tensor:
    horizon = torch.arange(pred_len, dtype=torch.float32)
    normalized_time = torch.linspace(-1.0, 1.0, pred_len, dtype=torch.float32)
    constants = torch.tensor([8.0, 32.0, 128.0, 512.0], dtype=torch.float32)
    decays = torch.exp(-(horizon[:, None] + 1.0) / constants[None, :])
    design = torch.cat(
        [torch.ones(pred_len, 1), normalized_time[:, None], decays], dim=1
    )
    basis, _ = torch.linalg.qr(design, mode="reduced")
    return basis * math.sqrt(pred_len)


def stable_multiscale_basis(pred_len: int, basis_dim: int) -> torch.Tensor:
    """Compatibility helper retained for read-only diagnostics."""
    if basis_dim == 6:
        return interpretable_forecast_basis(pred_len)
    horizon = torch.arange(pred_len, dtype=torch.float32)
    constants = torch.tensor([4.0, 8.0, 16.0, 32.0, 64.0], dtype=torch.float32)
    decays = torch.exp(-(horizon[:, None] + 1.0) / constants[None, :])
    frequencies = torch.arange(basis_dim - len(constants), dtype=torch.float32)
    cosines = torch.cos(math.pi * (horizon[:, None] + 0.5) * frequencies[None, :] / pred_len)
    basis, _ = torch.linalg.qr(torch.cat([decays, cosines], dim=1), mode="reduced")
    return basis * math.sqrt(pred_len)


def global_feature_families(physics: torch.Tensor) -> tuple[torch.Tensor, ...]:
    if physics.shape[-1] != 68:
        raise ValueError("expected 60 global I/Q plus 8 anchor-dynamics features")
    return (
        physics[:, :14],
        physics[:, 14:32],
        physics[:, 32:40],
        physics[:, 40:60],
        physics[:, 60:68],
    )


def anchor_orthogonal_residual_geometry(
    source: torch.Tensor, anchors: torch.Tensor, rank: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build an orthonormal residual basis in the complement of the anchor span."""
    source64 = source.double()
    anchors64 = anchors.double()
    _, anchor_singular, anchor_right = torch.linalg.svd(anchors64, full_matrices=False)
    anchor_tolerance = (
        max(anchors64.shape)
        * torch.finfo(anchors64.dtype).eps
        * anchor_singular.max().clamp_min(torch.finfo(anchors64.dtype).tiny)
    )
    anchor_rank = int((anchor_singular > anchor_tolerance).sum())
    if anchor_rank == 0:
        raise ValueError("semantic anchors have zero numerical rank")
    anchor_basis = anchor_right[:anchor_rank]

    centered = source64 - source64.mean(dim=0, keepdim=True)
    orthogonal_source = centered - (centered @ anchor_basis.transpose(0, 1)) @ anchor_basis
    _, residual_singular, residual_right = torch.linalg.svd(orthogonal_source, full_matrices=False)
    residual_tolerance = (
        max(orthogonal_source.shape)
        * torch.finfo(orthogonal_source.dtype).eps
        * residual_singular.max().clamp_min(torch.finfo(orthogonal_source.dtype).tiny)
    )
    available_rank = int((residual_singular > residual_tolerance).sum())
    if available_rank < rank:
        raise ValueError(f"anchor-orthogonal source span has rank {available_rank}, below requested {rank}")
    residual_basis = residual_right[:rank]
    residual_basis = residual_basis - (
        residual_basis @ anchor_basis.transpose(0, 1)
    ) @ anchor_basis
    residual_basis = torch.linalg.qr(residual_basis.transpose(0, 1), mode="reduced").Q.transpose(0, 1)
    return residual_basis.float(), anchor_basis.float(), orthogonal_source.float()


def vocabulary_residual_geometry(
    vocabulary: torch.Tensor, anchors: torch.Tensor, rank: int
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Principal vocabulary directions in the exact complement of the semantic anchors."""
    vocabulary64 = vocabulary.detach().double()
    anchors64 = anchors.detach().double()
    _, anchor_singular, anchor_right = torch.linalg.svd(anchors64, full_matrices=False)
    tolerance = (
        max(anchors64.shape)
        * torch.finfo(anchors64.dtype).eps
        * anchor_singular.max().clamp_min(torch.finfo(anchors64.dtype).tiny)
    )
    anchor_rank = int((anchor_singular > tolerance).sum())
    if anchor_rank == 0:
        raise ValueError("semantic anchors have zero numerical rank")
    anchor_basis = anchor_right[:anchor_rank]

    centered = vocabulary64 - vocabulary64.mean(dim=0, keepdim=True)
    covariance = centered.transpose(0, 1) @ centered / float(centered.shape[0])
    projector = torch.eye(covariance.shape[0], dtype=covariance.dtype) - (
        anchor_basis.transpose(0, 1) @ anchor_basis
    )
    covariance = projector @ covariance @ projector
    eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
    positive = eigenvalues > torch.finfo(eigenvalues.dtype).eps * eigenvalues.abs().max()
    if int(positive.sum()) < rank:
        raise ValueError(f"anchor-complement vocabulary covariance has rank below {rank}")
    basis = eigenvectors[:, -rank:].transpose(0, 1).contiguous()
    basis = basis - (basis @ anchor_basis.transpose(0, 1)) @ anchor_basis
    basis = torch.linalg.qr(basis.transpose(0, 1), mode="reduced").Q.transpose(0, 1)
    residual_rms_norm = float(eigenvalues[-rank:].clamp_min(0.0).sum().sqrt())
    return basis.float(), anchor_basis.float(), residual_rms_norm


class AnchoredOrthogonalReprogramming(nn.Module):
    """Full-rank non-saturating isometry from numeric tokens to vocabulary geometry."""

    def __init__(
        self, d_target: int, rank: int, source_norm: float, anchor_norm: float, residual_norm: float
    ) -> None:
        super().__init__()
        if d_target != rank:
            raise ValueError("full-rank reprogramming requires rank == numeric token dimension")
        codes = nn.Linear(d_target, rank, bias=False)
        nn.init.eye_(codes.weight)
        self.codes = orthogonal(
            codes,
            name="weight",
            orthogonal_map="householder",
            use_trivialization=True,
        )
        self.input_norm = nn.LayerNorm(d_target, elementwise_affine=False)
        self.source_norm = float(source_norm)
        self.anchor_norm = float(anchor_norm)
        self.residual_norm = float(residual_norm)
        self.combined_norm = math.sqrt(self.anchor_norm**2 + self.residual_norm**2)
    def coordinate_state(self, target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        normalized = self.input_norm(target)
        coordinates = self.codes(normalized)
        scaled = coordinates * (self.residual_norm / math.sqrt(float(coordinates.shape[-1])))
        return normalized, coordinates, scaled

    def forward(
        self,
        target: torch.Tensor,
        family_ids: torch.Tensor,
        anchors: torch.Tensor,
        residual_basis: torch.Tensor,
    ) -> torch.Tensor:
        _, _, coefficients = self.coordinate_state(target)
        residual = torch.einsum("blr,rd->bld", coefficients, residual_basis)
        semantic_anchor = anchors.index_select(0, family_ids).unsqueeze(0)
        programmed = semantic_anchor + residual
        return programmed * (self.source_norm / self.combined_norm)

class DomainConditionedTokenAffine(nn.Module):
    """One shared, identity-initialized affine map from observable domain metadata."""

    def __init__(self, metadata_dim: int, width: int, rank: int, scale: float) -> None:
        super().__init__()
        self.scale = float(scale)
        self.down = nn.Linear(metadata_dim, rank, bias=False)
        self.up = nn.Linear(rank, 2 * width, bias=False)
        nn.init.zeros_(self.up.weight)

    def modulation(self, metadata: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        state = self.up(torch.nn.functional.gelu(self.down(metadata.float())))
        gamma, beta = state.chunk(2, dim=-1)
        return self.scale * torch.tanh(gamma), self.scale * torch.tanh(beta)

    def forward(
        self, tokens: torch.Tensor, metadata: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        gamma, beta = self.modulation(metadata)
        conditioned = tokens * (1.0 + gamma.unsqueeze(1)) + beta.unsqueeze(1)
        return conditioned, gamma, beta


class PhysicsTokenLLM(nn.Module):
    """Retrieved numeric examples and the current query passed through frozen GPT-2."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.use_llm = bool(config.use_llm)
        if self.use_llm:
            path = Path(config.llm_path)
            if not path.exists():
                raise FileNotFoundError(f"GPT-2 checkpoint not found: {path}")
            tokenizer = GPT2Tokenizer.from_pretrained(path, local_files_only=True)
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
            self.backbone = GPT2Model.from_pretrained(path, local_files_only=True)
            if not 1 <= config.llm_layers <= len(self.backbone.h):
                raise ValueError("llm_layers exceeds the local GPT-2 checkpoint")
            self.backbone.h = nn.ModuleList(list(self.backbone.h[: config.llm_layers]))
            self.backbone.config.n_layer = config.llm_layers
            for parameter in self.backbone.parameters():
                parameter.requires_grad = False
            hidden = int(self.backbone.config.n_embd)
            with torch.no_grad():
                ids = tokenizer(
                    PHYSICS_PROMPT,
                    truncation=True,
                    max_length=config.llm_prompt_max_tokens,
                    return_tensors="pt",
                )["input_ids"]
                prompt = self.backbone.wte(ids).squeeze(0).float()
                source_ids = tokenizer(SOURCE_PROTOTYPE_TEXT, add_special_tokens=False)["input_ids"]
                source_ids = list(dict.fromkeys(int(value) for value in source_ids))
                source = self.backbone.wte(torch.tensor(source_ids)).float()
                anchors = []
                for text in FAMILY_ANCHOR_TEXTS:
                    anchor_ids = tokenizer(text, add_special_tokens=False)["input_ids"]
                    anchors.append(self.backbone.wte(torch.tensor(anchor_ids)).mean(dim=0).float())
                anchors = torch.stack(anchors)
                anchor_norm = float(anchors.norm(dim=1).mean())
                anchors = anchors * (
                    anchor_norm / anchors.norm(dim=1, keepdim=True).clamp_min(1e-8)
                )
                residual_basis, anchor_span_basis, residual_norm = vocabulary_residual_geometry(
                    self.backbone.wte.weight.float(), anchors, config.reprogramming_rank
                )
                source_norm = float(source.norm(dim=1).mean())
            def text_embeddings(text: str) -> torch.Tensor:
                text_ids = tokenizer(text, add_special_tokens=False, return_tensors="pt")["input_ids"]
                return self.backbone.wte(text_ids).squeeze(0).float()

            self.register_buffer("prompt", prompt)
            self.register_buffer("example_history_prompt", text_embeddings(EXAMPLE_HISTORY_PROMPT))
            self.register_buffer("example_outcome_prompt", text_embeddings(EXAMPLE_OUTCOME_PROMPT))
            self.register_buffer("query_prompt", text_embeddings(QUERY_PROMPT))
            self.register_parameter("soft_prompt_delta", None)
            self.register_buffer("source_prototypes", source)
            self.register_buffer("semantic_anchors", anchors)
            self.register_buffer("anchor_span_basis", anchor_span_basis)
            self.register_buffer("residual_basis", residual_basis)
            self.fallback = None
            self.reprogramming = AnchoredOrthogonalReprogramming(
                config.numeric_token_dim,
                config.reprogramming_rank,
                source_norm,
                anchor_norm,
                residual_norm,
            )
        else:
            self.backbone = None
            hidden = config.d_model
            self.register_buffer("prompt", torch.empty(0))
            self.register_buffer("example_history_prompt", torch.empty(0))
            self.register_buffer("example_outcome_prompt", torch.empty(0))
            self.register_buffer("query_prompt", torch.empty(0))
            self.register_parameter("soft_prompt_delta", None)
            self.register_buffer("source_prototypes", torch.empty(0))
            self.register_buffer("semantic_anchors", torch.empty(0))
            self.register_buffer("anchor_span_basis", torch.empty(0))
            self.register_buffer("residual_basis", torch.empty(0))
            layer = nn.TransformerEncoderLayer(
                d_model=hidden,
                nhead=4,
                dim_feedforward=4 * hidden,
                dropout=config.dropout,
                batch_first=True,
                norm_first=True,
            )
            self.fallback = nn.TransformerEncoder(layer, num_layers=2)
            self.reprogramming = nn.Linear(config.numeric_token_dim, hidden)
        temporal_widths = (8, 40, 40, 96)
        global_widths = (14, 18, 8, 20, 8)
        self.temporal_family_projection = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(width, config.numeric_token_dim),
                    nn.GELU(),
                    nn.LayerNorm(config.numeric_token_dim),
                )
                for width in temporal_widths
            ]
        )
        self.global_family_projection = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(width, config.numeric_token_dim),
                    nn.GELU(),
                    nn.LayerNorm(config.numeric_token_dim),
                )
                for width in global_widths
            ]
        )
        self.metadata_projection = nn.Sequential(
            nn.Linear(config.metadata_dim, config.numeric_token_dim),
            nn.GELU(),
            nn.LayerNorm(config.numeric_token_dim),
        )
        self.condition_affine = DomainConditionedTokenAffine(
            config.metadata_dim,
            config.numeric_token_dim,
            config.condition_adapter_rank,
            config.condition_adapter_scale,
        )
        self.task_adapter = nn.Sequential(
            nn.Linear(config.numeric_token_dim, config.task_adapter_rank, bias=False),
            nn.GELU(),
            nn.Linear(config.task_adapter_rank, config.numeric_token_dim, bias=False),
        )
        nn.init.zeros_(self.task_adapter[-1].weight)
        self.temporal_position_embedding = nn.Parameter(torch.zeros(8, config.numeric_token_dim))
        self.forecast_query = nn.Parameter(
            torch.zeros(1, config.query_count, config.numeric_token_dim)
        )
        self.query_role_embedding = nn.Parameter(torch.zeros(config.query_count, config.numeric_token_dim))
        self.outcome_mode_embedding = nn.Parameter(
            torch.zeros(config.forecast_basis_dim, config.numeric_token_dim)
        )
        self.outcome_value_direction = nn.Parameter(
            torch.zeros(config.forecast_basis_dim, config.numeric_token_dim)
        )
        self.query_projection = nn.Sequential(
            nn.Linear(hidden, config.d_model),
            nn.GELU(),
            nn.LayerNorm(config.d_model),
        )
        nn.init.normal_(self.temporal_position_embedding, std=0.02)
        nn.init.normal_(self.forecast_query, std=0.02)
        nn.init.normal_(self.query_role_embedding, std=0.01)
        nn.init.normal_(self.outcome_mode_embedding, std=0.01)
        nn.init.normal_(self.outcome_value_direction, std=0.02)
        family_ids = [4, 5, 6, 7, 7, 8]
        family_ids.extend([family for _ in range(8) for family in range(4)])
        family_ids.extend([9] * config.query_count)
        self.register_buffer("family_ids", torch.tensor(family_ids, dtype=torch.long))
        bank_size = config.exemplar_bank_size
        key_width = config.metadata_dim + config.physical_feature_dim
        self.register_buffer(
            "exemplar_patches",
            torch.zeros(bank_size, 8, config.patch_len, config.time_channel_dim),
        )
        self.register_buffer(
            "exemplar_physics",
            torch.zeros(bank_size, config.physical_feature_dim),
        )
        self.register_buffer("exemplar_metadata", torch.zeros(bank_size, config.metadata_dim))
        self.register_buffer(
            "exemplar_coefficients",
            torch.zeros(bank_size, config.forecast_basis_dim),
        )
        self.register_buffer("exemplar_keys", torch.zeros(bank_size, key_width))
        self.register_buffer("exemplar_key_center", torch.zeros(key_width))
        self.register_buffer("exemplar_key_scale", torch.ones(key_width))
        self.register_buffer("exemplar_sample_indices", torch.full((bank_size,), -1, dtype=torch.long))
        self.register_buffer("exemplar_groups", torch.full((bank_size,), -1, dtype=torch.long))
        self.register_buffer("exemplar_ready", torch.tensor(False))

    @torch.no_grad()
    def install_exemplar_bank(
        self,
        patches: torch.Tensor,
        physics: torch.Tensor,
        metadata: torch.Tensor,
        coefficients: torch.Tensor,
        sample_indices: torch.Tensor,
        groups: torch.Tensor,
    ) -> None:
        expected = self.config.exemplar_bank_size
        shapes = {
            "patches": (expected, 8, self.config.patch_len, self.config.time_channel_dim),
            "physics": (expected, self.config.physical_feature_dim),
            "metadata": (expected, self.config.metadata_dim),
            "coefficients": (expected, self.config.forecast_basis_dim),
            "sample_indices": (expected,),
            "groups": (expected,),
        }
        values = {
            "patches": patches,
            "physics": physics,
            "metadata": metadata,
            "coefficients": coefficients,
            "sample_indices": sample_indices,
            "groups": groups,
        }
        invalid = {name: tuple(value.shape) for name, value in values.items() if tuple(value.shape) != shapes[name]}
        if invalid:
            raise ValueError(f"unexpected V21 exemplar bank shapes: {invalid}")
        keys = torch.cat((metadata.float(), physics.float()), dim=1)
        center = keys.mean(dim=0)
        raw_scale = keys.std(dim=0, unbiased=False)
        metadata_scale = raw_scale[: self.config.metadata_dim]
        physics_scale = raw_scale[self.config.metadata_dim :]
        metadata_floor = metadata_scale.max().clamp_min(1e-4) * 0.10
        physics_floor = physics_scale.max().clamp_min(1e-4) * 0.10
        scale = torch.cat(
            (metadata_scale.clamp_min(metadata_floor), physics_scale.clamp_min(physics_floor))
        )
        self.exemplar_patches.copy_(patches.float())
        self.exemplar_physics.copy_(physics.float())
        self.exemplar_metadata.copy_(metadata.float())
        self.exemplar_coefficients.copy_(coefficients.float())
        self.exemplar_keys.copy_((keys - center) / scale)
        self.exemplar_key_center.copy_(center)
        self.exemplar_key_scale.copy_(scale)
        self.exemplar_sample_indices.copy_(sample_indices.long())
        self.exemplar_groups.copy_(groups.long())
        self.exemplar_ready.fill_(True)

    def _content_tokens(
        self, patches: torch.Tensor, physics: torch.Tensor, metadata: torch.Tensor
    ) -> torch.Tensor:
        amplitude = patches[..., 0].reshape(patches.shape[0], 8, 8)
        texture = patches[..., 1:6].reshape(patches.shape[0], 8, 40)
        innovation = patches[..., 6:11].reshape(patches.shape[0], 8, 40)
        complex_products = patches[..., 11:23].reshape(patches.shape[0], 8, 96)
        temporal = []
        for values, projection in zip(
            (amplitude, texture, innovation, complex_products), self.temporal_family_projection
        ):
            temporal.append(projection(values))
        temporal_tokens = torch.stack(temporal, dim=2)
        temporal_tokens = temporal_tokens + self.temporal_position_embedding[None, :, None, :]
        temporal_tokens = temporal_tokens.reshape(patches.shape[0], 32, -1)
        global_tokens = torch.stack(
            [projection(values) for projection, values in zip(self.global_family_projection, global_feature_families(physics))],
            dim=1,
        )
        metadata_token = self.metadata_projection(metadata.float()).unsqueeze(1)
        numeric = torch.cat([global_tokens, metadata_token, temporal_tokens], dim=1)
        numeric, _, _ = self.condition_affine(numeric, metadata)
        return numeric + self.task_adapter(numeric)

    def _numeric_tokens(
        self, patches: torch.Tensor, physics: torch.Tensor, metadata: torch.Tensor
    ) -> torch.Tensor:
        numeric = self._content_tokens(patches, physics, metadata)
        query = self.forecast_query.expand(patches.shape[0], -1, -1)
        query = query + self.query_role_embedding[None]
        return torch.cat([numeric, query], dim=1)

    def _outcome_tokens(self, coefficients: torch.Tensor, metadata: torch.Tensor) -> torch.Tensor:
        tokens = self.outcome_mode_embedding[None] + (
            coefficients.unsqueeze(-1) * self.outcome_value_direction[None]
        )
        tokens, _, _ = self.condition_affine(tokens, metadata)
        return tokens + self.task_adapter(tokens)

    def _program(self, tokens: torch.Tensor, family_ids: torch.Tensor) -> torch.Tensor:
        if not self.use_llm:
            return self.reprogramming(tokens)
        anchors = self.semantic_anchors.to(device=tokens.device, dtype=tokens.dtype)
        basis = self.residual_basis.to(device=tokens.device, dtype=tokens.dtype)
        return self.reprogramming(tokens, family_ids.to(tokens.device), anchors, basis)

    def _retrieve(
        self,
        physics: torch.Tensor,
        metadata: torch.Tensor,
        sample_indices: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        query = torch.cat((metadata.float(), physics.float()), dim=1)
        query = (query - self.exemplar_key_center) / self.exemplar_key_scale
        distances = torch.cdist(query, self.exemplar_keys.float())
        if sample_indices is not None:
            same_sample = sample_indices.long().unsqueeze(1) == self.exemplar_sample_indices.unsqueeze(0)
            distances = distances.masked_fill(same_sample, float("inf"))
        selected_distances, selected = torch.topk(
            distances, k=self.config.exemplar_count, dim=1, largest=False, sorted=True
        )
        return selected, selected_distances

    def _exemplar_sequence(
        self,
        physics: torch.Tensor,
        retrieval_metadata: torch.Tensor,
        sample_indices: torch.Tensor | None,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor | None, Dict[str, torch.Tensor]]:
        zero = physics.new_zeros(())
        if not self.config.use_exemplar_prompt or not bool(self.exemplar_ready.item()):
            return None, {
                "exemplar_retrieval_distance_mean": zero,
                "exemplar_retrieval_distance_max": zero,
                "exemplar_prompt_active": zero,
            }
        selected, distances = self._retrieve(physics, retrieval_metadata, sample_indices)
        batch_size, count = selected.shape
        flat = selected.reshape(-1)
        example_patches = self.exemplar_patches.index_select(0, flat)
        example_physics = self.exemplar_physics.index_select(0, flat)
        example_metadata = self.exemplar_metadata.index_select(0, flat)
        example_coefficients = self.exemplar_coefficients.index_select(0, flat)
        history = self._content_tokens(example_patches, example_physics, example_metadata)
        history_ids = self.family_ids[:-self.config.query_count]
        history = self._program(history, history_ids).reshape(batch_size, count, 38, -1)
        outcome = self._outcome_tokens(example_coefficients, example_metadata)
        outcome_ids = self.family_ids.new_full((self.config.forecast_basis_dim,), 9)
        outcome = self._program(outcome, outcome_ids).reshape(
            batch_size, count, self.config.forecast_basis_dim, -1
        )
        parts = []
        for index in range(count):
            if self.use_llm:
                history_prompt = self.example_history_prompt.to(device=physics.device, dtype=dtype)
                outcome_prompt = self.example_outcome_prompt.to(device=physics.device, dtype=dtype)
                parts.extend(
                    (
                        history_prompt.unsqueeze(0).expand(batch_size, -1, -1),
                        history[:, index],
                        outcome_prompt.unsqueeze(0).expand(batch_size, -1, -1),
                        outcome[:, index],
                    )
                )
            else:
                parts.extend((history[:, index], outcome[:, index]))
        return torch.cat(parts, dim=1), {
            "exemplar_retrieval_distance_mean": distances.mean(),
            "exemplar_retrieval_distance_max": distances.max(),
            "exemplar_prompt_active": distances.new_ones(()),
        }

    def adaptation_penalty(self, metadata: torch.Tensor) -> torch.Tensor:
        gamma, beta = self.condition_affine.modulation(metadata)
        penalty = (gamma / self.config.condition_adapter_scale).square().mean()
        penalty = penalty + (beta / self.config.condition_adapter_scale).square().mean()
        if self.soft_prompt_delta is not None:
            penalty = penalty + torch.tanh(self.soft_prompt_delta).square().mean()
        return penalty

    def adaptation_diagnostics(self, metadata: torch.Tensor) -> Dict[str, torch.Tensor]:
        gamma, beta = self.condition_affine.modulation(metadata)
        update_rms = torch.cat((gamma, beta), dim=-1).square().mean().sqrt()
        if self.soft_prompt_delta is None:
            prompt_rms = update_rms.new_zeros(())
        else:
            prompt_delta = self.config.prompt_delta_scale * torch.tanh(self.soft_prompt_delta)
            prompt_rms = prompt_delta.square().mean().sqrt()
        return {
            "condition_adapter_update_rms": update_rms,
            "soft_prompt_delta_rms": prompt_rms,
        }

    def programmed_tokens(
        self, patches: torch.Tensor, physics: torch.Tensor, metadata: torch.Tensor
    ) -> torch.Tensor:
        numeric_tokens = self._numeric_tokens(patches, physics, metadata)
        return self._program(numeric_tokens, self.family_ids)

    def forward(
        self,
        patches: torch.Tensor,
        physics: torch.Tensor,
        metadata: torch.Tensor,
        retrieval_metadata: torch.Tensor | None = None,
        sample_indices: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        programmed = self.programmed_tokens(patches, physics, metadata)
        if retrieval_metadata is None:
            retrieval_metadata = metadata
        examples, retrieval = self._exemplar_sequence(
            physics, retrieval_metadata, sample_indices, programmed.dtype
        )
        if self.use_llm:
            prompt = self.prompt.to(device=patches.device, dtype=programmed.dtype)
            prompt = prompt.unsqueeze(0).expand(patches.shape[0], -1, -1)
            query_prompt = self.query_prompt.to(device=patches.device, dtype=programmed.dtype)
            query_prompt = query_prompt.unsqueeze(0).expand(patches.shape[0], -1, -1)
            sequence = [prompt]
            if examples is not None:
                sequence.append(examples)
            sequence.extend((query_prompt, programmed))
            self.backbone.eval()
            query_hidden = self.backbone(
                inputs_embeds=torch.cat(sequence, dim=1),
                use_cache=False,
            ).last_hidden_state[:, -self.config.query_count :]
        else:
            sequence = torch.cat((examples, programmed), dim=1) if examples is not None else programmed
            length = sequence.shape[1]
            mask = torch.full((length, length), float("-inf"), device=programmed.device, dtype=programmed.dtype)
            mask = torch.triu(mask, diagonal=1)
            query_hidden = self.fallback(sequence, mask=mask)[:, -self.config.query_count :]
        query_states = self.query_projection(query_hidden)
        return query_states, retrieval


class SeaClutterV21(nn.Module):
    """Frozen GPT path with retrieved numeric examples and six-mode direct decoding."""

    def __init__(
        self,
        config: ModelConfig,
        target_basis: torch.Tensor | None = None,
        target_mean: torch.Tensor | None = None,
        target_coefficient_center: torch.Tensor | None = None,
        target_coefficient_scale: torch.Tensor | None = None,
        legacy_query_gating: bool = False,
    ) -> None:
        super().__init__()
        config.validate()
        self.config = config
        self.legacy_query_gating = bool(legacy_query_gating)
        self.llm = PhysicsTokenLLM(config)
        if self.legacy_query_gating:
            self.llm.query_gate = nn.Linear(config.d_model, 1, bias=False)
            self.forecast_head = nn.Linear(config.d_model, config.forecast_basis_dim)
        else:
            self.forecast_head = nn.Linear(
                config.query_count * config.d_model,
                config.forecast_basis_dim,
            )
        nn.init.zeros_(self.forecast_head.weight)
        nn.init.zeros_(self.forecast_head.bias)
        if target_basis is None:
            target_basis = interpretable_forecast_basis(config.pred_len)
        if target_basis.shape != (config.pred_len, config.forecast_basis_dim):
            raise ValueError("target forecast basis has an unexpected shape")
        self.register_buffer("forecast_basis", target_basis.float())
        if target_mean is None:
            target_mean = torch.zeros(config.pred_len)
        self.register_buffer("forecast_basis_mean", target_mean.float().clamp(-config.texture_log_limit, config.texture_log_limit))
        if target_coefficient_center is None:
            target_coefficient_center = torch.zeros(config.forecast_basis_dim)
        if target_coefficient_scale is None:
            target_coefficient_scale = torch.ones(config.forecast_basis_dim)
        if target_coefficient_center.shape != (config.forecast_basis_dim,):
            raise ValueError("target coefficient center has an unexpected shape")
        if target_coefficient_scale.shape != (config.forecast_basis_dim,):
            raise ValueError("target coefficient scale has an unexpected shape")
        self.register_buffer("target_coefficient_center", target_coefficient_center.float())
        self.register_buffer("target_coefficient_scale", target_coefficient_scale.float().clamp_min(1e-8))

    @torch.no_grad()
    def install_exemplar_bank(
        self,
        patches: torch.Tensor,
        physics: torch.Tensor,
        metadata: torch.Tensor,
        coefficients: torch.Tensor,
        sample_indices: torch.Tensor,
        groups: torch.Tensor,
    ) -> None:
        whitened = (coefficients.float() - self.target_coefficient_center) / self.target_coefficient_scale
        self.llm.install_exemplar_bank(
            patches,
            physics,
            metadata,
            whitened,
            sample_indices,
            groups,
        )

    def _metadata(self, metadata: torch.Tensor) -> torch.Tensor:
        if self.training and self.config.metadata_dropout > 0.0:
            keep = torch.rand(metadata.shape[0], 1, device=metadata.device) >= self.config.metadata_dropout
            metadata = metadata * keep.to(metadata.dtype)
        return metadata.float()

    def physical_inputs(
        self, x: torch.Tensor, feature_affines: torch.Tensor
    ) -> tuple[Dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor]:
        raw = restore_physical(x, feature_affines)
        # V16's global complex rotation is intentionally disabled: every channel below
        # uses amplitude, power, spectrum magnitude, or z_t z*_{t-lag}, so it cancels exactly.
        coordinates = robust_iq_coordinates(raw, self.config)
        physics = torch.cat(
            [global_iq_features(coordinates, self.config), anchor_dynamics_features(coordinates)], dim=1
        )
        channels = temporal_iq_channels(coordinates, self.config)
        patches = patch_iq_features(channels, self.config)
        return coordinates, physics, channels, patches

    def forward(
        self,
        x: torch.Tensor,
        metadata: torch.Tensor,
        feature_affines: torch.Tensor,
        sample_indices: torch.Tensor | None = None,
    ) -> Dict[str, torch.Tensor]:
        if x.ndim != 3 or x.shape[1:] != (self.config.context_len, 3):
            raise ValueError("SeaClutterV21 expects [batch, 64, 3] historical I/Q/amplitude")
        coordinates, physics, channels, patches = self.physical_inputs(x, feature_affines)
        model_dtype = next(parameter for parameter in self.parameters() if parameter.is_floating_point()).dtype
        physics = physics.to(dtype=model_dtype)
        patches = patches.to(dtype=model_dtype)

        conditioned_metadata = self._metadata(metadata).to(dtype=model_dtype)
        query_states, retrieval = self.llm(
            patches,
            physics,
            conditioned_metadata,
            retrieval_metadata=metadata.float(),
            sample_indices=sample_indices,
        )
        concatenated_query_state = query_states.flatten(start_dim=1)
        if self.legacy_query_gating:
            query_logits = self.llm.query_gate(query_states).squeeze(-1)
            query_weights = torch.softmax(query_logits, dim=1)
            decoder_state = torch.sum(query_states * query_weights.unsqueeze(-1), dim=1)
        else:
            query_weights = torch.empty(0, device=query_states.device, dtype=query_states.dtype)
            decoder_state = concatenated_query_state
        coefficients = self.forecast_head(decoder_state)
        basis_mean = self.forecast_basis_mean.to(coefficients.dtype) * float(self.config.target_basis_mean_scale)
        direct = basis_mean[None] + torch.einsum("hk,bk->bh", self.forecast_basis.to(coefficients.dtype), coefficients)
        limit = self.config.texture_log_limit
        shrink = torch.as_tensor(self.config.output_shrinkage, device=direct.device, dtype=direct.dtype)
        forecast_log = shrink * limit * torch.tanh(direct / limit)
        history_anchor = coordinates["amplitude"].mean(dim=1, keepdim=True).clamp_min(1e-7)
        texture_amplitude = history_anchor * torch.exp(forecast_log)
        amplitude_scale = feature_affines[:, AMPLITUDE_INDEX, 0:1].float().abs()
        amplitude_offset = feature_affines[:, AMPLITUDE_INDEX, 1:2].float()
        adaptation = self.llm.adaptation_diagnostics(conditioned_metadata)
        common = {
            "provider_amplitude_scale": amplitude_scale,
            "provider_amplitude_offset": amplitude_offset,
            "forecast_basis": self.forecast_basis,
            "target_coefficient_center": self.target_coefficient_center,
            "target_coefficient_scale": self.target_coefficient_scale,
            "adapter_regularization": self.llm.adaptation_penalty(conditioned_metadata),
            "forecast_log_bound": (shrink * limit).detach(),
            **adaptation,
            **retrieval,
        }
        if not self.config.enable_speckle:
            return {
                "prediction_dataset": provider_amplitude(texture_amplitude, feature_affines),
                "raw_prediction": texture_amplitude,
                "texture_amplitude_raw": texture_amplitude,
                "forecast_log_correction": forecast_log,
                "forecast_direct": direct,
                "forecast_coefficients": coefficients,
                "forecast_shrinkage": shrink.detach(),
                "history_anchor_raw": history_anchor,
                "physical_features": physics,
                "temporal_channels": channels,
                "patch_features": patches,
                "query_states": query_states,
                "concatenated_query_state": concatenated_query_state,
                "decoder_query_state": decoder_state,
                "query_weights": query_weights,
                "amplitude_consistency_relative_error": coordinates["amplitude_consistency"],
                **common,
            }

        speckle = conditional_speckle_moments(
            coordinates,
            self.config.pred_len,
            self.config.speckle_covariance_shrinkage,
            self.config.speckle_texture_scale,
        )
        speckle_ratio = speckle["amplitude_ratio"].to(texture_amplitude.dtype)
        point_raw = texture_amplitude
        physical_scale = texture_amplitude / speckle["baseline_amplitude"][:, None].clamp_min(1e-7)
        rice_nu_raw = physical_scale * speckle["mean"].abs().to(physical_scale.dtype)
        rice_sigma_raw = physical_scale * torch.sqrt(0.5 * speckle["variance"]).to(physical_scale.dtype)
        prediction = provider_amplitude(point_raw, feature_affines)
        return {
            "prediction_dataset": prediction,
            "raw_prediction": point_raw,
            "texture_amplitude_raw": texture_amplitude,
            "forecast_log_correction": forecast_log,
            "forecast_direct": direct,
            "forecast_coefficients": coefficients,
            "forecast_shrinkage": shrink.detach(),
            "history_anchor_raw": history_anchor,
            "speckle_amplitude_ratio": speckle_ratio,
            "speckle_complex_mean": torch.view_as_real(speckle["mean"]),
            "speckle_complex_variance": speckle["variance"],
            "speckle_stationary_variance": speckle["stationary_variance"],
            "speckle_autocovariance": torch.view_as_real(speckle["autocovariance"]),
            "speckle_predictable_power_fraction": speckle["predictable_power_fraction"],
            "rice_nu_relative_to_anchor": rice_nu_raw / history_anchor,
            "rice_sigma_relative_to_anchor": rice_sigma_raw / history_anchor,
            "physical_features": physics,
            "temporal_channels": channels,
            "patch_features": patches,
            "query_states": query_states,
            "concatenated_query_state": concatenated_query_state,
            "decoder_query_state": decoder_state,
            "query_weights": query_weights,
            "amplitude_consistency_relative_error": coordinates["amplitude_consistency"],
            **common,
        }

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from .config import ModelConfig, project_root
from .losses import forecast_objective
from .model import SeaClutterV21


def synthetic_batch(batch_size: int, device: torch.device):
    amplitude = torch.rand(batch_size, 64, 1, device=device) + 1.0
    phase = torch.rand(batch_size, 64, 1, device=device) * (2.0 * torch.pi)
    inputs = torch.cat(
        (amplitude * torch.cos(phase), amplitude * torch.sin(phase), amplitude), dim=-1
    )
    metadata = torch.rand(batch_size, 14, device=device)
    affines = torch.zeros(batch_size, 3, 2, device=device)
    affines[:, :, 0] = 1.0
    target = torch.rand(batch_size, 64, device=device) + 1.0
    groups = torch.arange(batch_size, device=device).remainder(8)
    return inputs, metadata, affines, target, groups


@torch.no_grad()
def install_exemplar_bank(model: SeaClutterV21, device: torch.device) -> None:
    size = model.config.exemplar_bank_size
    inputs, metadata, affines, _, groups = synthetic_batch(size, device)
    _, physics, _, patches = model.physical_inputs(inputs, affines)
    coefficients = torch.randn(size, model.config.forecast_basis_dim, device=device) * 0.05
    model.install_exemplar_bank(
        patches,
        physics,
        metadata,
        coefficients,
        torch.arange(size, device=device),
        groups,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--llm-path", type=Path, default=project_root() / "hf" / "gpt2")
    args = parser.parse_args()

    device = torch.device("cuda")
    model = SeaClutterV21(ModelConfig(llm_path=str(args.llm_path))).to(device)
    install_exemplar_bank(model, device)
    model.train()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    inputs, metadata, affines, target, groups = synthetic_batch(args.batch_size, device)
    outputs = model(inputs, metadata, affines)
    loss = forecast_objective(outputs, target, groups=groups).primary
    loss.backward()
    torch.cuda.synchronize()
    print(
        f"batch_size={args.batch_size} "
        f"peak_allocated_mib={torch.cuda.max_memory_allocated() / 1048576.0:.1f} "
        f"peak_reserved_mib={torch.cuda.max_memory_reserved() / 1048576.0:.1f}",
        flush=True,
    )


if __name__ == "__main__":
    main()

"""Verify the deployed V21 environment and all visible CUDA devices."""

from __future__ import annotations

import torch

import method.V21.test_v21 as v21_tests


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    if torch.cuda.device_count() != 8:
        raise RuntimeError(f"expected 8 CUDA devices, found {torch.cuda.device_count()}")
    for index in range(torch.cuda.device_count()):
        value = torch.ones(1024, device=f"cuda:{index}")
        if value.sum().item() != 1024:
            raise RuntimeError(f"CUDA tensor check failed on device {index}")
    tests = [getattr(v21_tests, name) for name in dir(v21_tests) if name.startswith("test_")]
    for test in tests:
        test()
    print(
        f"V21_SERVER_OK torch={torch.__version__} cuda={torch.version.cuda} "
        f"devices={torch.cuda.device_count()} tests={len(tests)}"
    )


if __name__ == "__main__":
    main()

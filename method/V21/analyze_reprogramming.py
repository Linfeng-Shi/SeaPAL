from __future__ import annotations

import json
from pathlib import Path

import torch

try:
    from .config import project_root
    from .data import adapted_loader
    from .diagnostics import training_representation_snapshot
    from .experiments import _args, _split
    from .metrics import write_json
    from .model import SeaClutterV21
    from .run_experiment import configs_from_args, parser
    from .trainer import set_seed
except ImportError:
    from config import project_root
    from data import adapted_loader
    from diagnostics import training_representation_snapshot
    from experiments import _args, _split
    from metrics import write_json
    from model import SeaClutterV21
    from run_experiment import configs_from_args, parser
    from trainer import set_seed


def main() -> None:
    argument_parser = parser()
    argument_parser.description = "Read-only V15 representation audit; no optimizer or parameter update is created"
    argument_parser.add_argument(
        "--diagnostic-output",
        type=Path,
        default=project_root() / "method" / "V15" / "diagnostics" / "representation.json",
    )
    args = argument_parser.parse_args()
    args.project_root = str(project_root())
    data_config, model_config, train_config = configs_from_args(args)
    data_config.validate()
    model_config.validate()
    set_seed(train_config.seed)
    provider_args = _args(
        args,
        radar_journal_train_ratio=0.6,
        radar_journal_val_ratio=0.1,
        radar_journal_split_seed=2026,
    )
    training = _split(provider_args, "train")
    _, loader = adapted_loader(training, min(16, train_config.eval_batch_size), train_config.seed, False)
    cpu_batch = next(iter(loader))
    if train_config.device.lower().startswith("cuda") and torch.cuda.is_available():
        device = torch.device(train_config.device)
    else:
        device = torch.device("cpu")
    batch = {name: value.to(device) for name, value in cpu_batch.items()}
    model = SeaClutterV21(model_config).to(device).eval()
    report = training_representation_snapshot(model, batch, epoch=0)
    report["audit_contract"] = {
        "split": "fixed Task5 training inputs only",
        "validation_or_test_constructed": False,
        "optimizer_created": False,
        "parameters_updated": False,
    }
    report["optimizer_created"] = False
    report["parameters_updated"] = False
    write_json(args.diagnostic_output, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

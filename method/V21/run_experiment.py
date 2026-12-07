from __future__ import annotations

import argparse
from pathlib import Path

try:
    from .config import DataConfig, ModelConfig, TrainConfig, project_root
    from .experiments import build_experiment
    from .trainer import evaluate_selected_experiment, train_experiment
except ImportError:
    from config import DataConfig, ModelConfig, TrainConfig, project_root
    from experiments import build_experiment
    from trainer import evaluate_selected_experiment, train_experiment


def parser() -> argparse.ArgumentParser:
    root = project_root()
    result = argparse.ArgumentParser(description="V21 retrieval-conditioned in-context sea-clutter forecasting")
    result.add_argument("--task", choices=("task1", "task2", "task3", "task4", "task5"), default="task5")
    result.add_argument("--run-name", default="")
    result.add_argument("--root-path", type=Path, default=root / "dataset" / "sea_clutter")
    result.add_argument("--output-root", type=Path, default=root / "method" / "V21" / "outputs")
    result.add_argument("--data-path", default="")
    result.add_argument("--seq-len", type=int, default=64)
    result.add_argument("--label-len", type=int, default=64)
    result.add_argument("--pred-len", type=int, default=64)
    result.add_argument("--train-stride", type=int, default=10)
    result.add_argument("--predict-stride", type=int, default=10)
    result.add_argument("--train-sea-state", type=int, default=5)
    result.add_argument("--sea-states", default="4,5")
    result.add_argument(
        "--test-sea-states",
        default="",
        help="Task 2 external test sea states; empty means the other high sea state (4 or 5).",
    )
    result.add_argument("--radar-journal-train-ratio", type=float, default=None)
    result.add_argument("--radar-journal-val-ratio", type=float, default=None)
    result.add_argument("--radar-journal-sequence-mode", default="range_bin")
    result.add_argument("--radar-journal-split-mode", default="time")
    result.add_argument("--radar-journal-split-seed", type=int, default=2026)
    result.add_argument("--radar-journal-split-context", default="independent")
    result.add_argument("--radar-journal-roll-window", type=int, default=16)
    result.add_argument("--radar-journal-lag-list", default="1,2,3,5,10,20")
    result.add_argument("--radar-journal-range-bins", default="")
    result.add_argument("--radar-journal-recursive-data", type=int, default=0)
    result.add_argument("--d-model", type=int, default=160)
    result.add_argument("--dropout", type=float, default=0.10)
    result.add_argument("--metadata-dropout", type=float, default=0.20)
    result.add_argument("--patch-len", type=int, default=8)
    result.add_argument("--patch-stride", type=int, default=8)
    result.add_argument("--forecast-basis-dim", type=int, default=6)
    result.add_argument("--reprogramming-rank", type=int, default=160)
    result.add_argument("--output-shrinkage", type=float, default=0.43)
    result.add_argument("--llm-path", type=Path, default=root / "hf" / "gpt2")
    result.add_argument("--llm-layers", type=int, default=12)
    result.add_argument("--disable-llm", action="store_true")
    result.add_argument("--disable-exemplar-prompt", action="store_true")
    result.add_argument("--disable-speckle", action="store_true")
    result.add_argument("--epochs", type=int, default=100)
    result.add_argument("--batch-size", type=int, default=2)
    result.add_argument("--eval-batch-size", type=int, default=2)
    result.add_argument("--server-batch-override", action="store_true")
    result.add_argument("--learning-rate", type=float, default=1e-3)
    result.add_argument("--weight-decay", type=float, default=0.0)
    result.add_argument("--gradient-clip", type=float, default=1.0)
    result.add_argument("--cosine-t-max", type=int, default=30)
    result.add_argument("--cosine-eta-min", type=float, default=5e-5)
    result.add_argument("--early-stop-warmup-epochs", type=int, default=20)
    result.add_argument("--early-stop-patience", type=int, default=10)
    result.add_argument("--early-stop-min-delta", type=float, default=1e-6)
    result.add_argument("--num-workers", type=int, default=0)
    result.add_argument("--seed", type=int, default=2026)
    result.add_argument("--device", default="cuda")
    result.add_argument("--log-interval", type=int, default=100)
    result.add_argument("--max-train-batches", type=int, default=0)
    result.add_argument("--max-eval-batches", type=int, default=0)
    result.add_argument("--resume", action="store_true")
    result.add_argument("--test-mode", action="store_true")
    result.add_argument("--tuning-mode", action="store_true")
    result.add_argument("--skip-test", action="store_true")
    result.add_argument("--ema-decay", type=float, default=0.9995)
    result.add_argument("--ema-warmup-steps", type=int, default=200)
    result.add_argument("--evaluate-checkpoint", type=Path, default=None)
    return result


def configs_from_args(args) -> tuple[DataConfig, ModelConfig, TrainConfig]:
    data_config = DataConfig(
        context_len=args.seq_len,
        label_len=args.label_len,
        pred_len=args.pred_len,
        train_stride=args.train_stride,
        predict_stride=args.predict_stride,
    )
    model_config = ModelConfig(
        context_len=args.seq_len,
        pred_len=args.pred_len,
        d_model=args.d_model,
        dropout=args.dropout,
        metadata_dropout=args.metadata_dropout,
        patch_len=args.patch_len,
        patch_stride=args.patch_stride,
        forecast_basis_dim=args.forecast_basis_dim,
        reprogramming_rank=args.reprogramming_rank,
        output_shrinkage=args.output_shrinkage,
        llm_path=str(args.llm_path),
        llm_layers=args.llm_layers,
        use_llm=not args.disable_llm,
        use_exemplar_prompt=not args.disable_exemplar_prompt,
        enable_speckle=not args.disable_speckle,
        test_mode=args.test_mode,
        tuning_mode=args.tuning_mode,
    )
    train_config = TrainConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        eval_batch_size=args.eval_batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        gradient_clip=args.gradient_clip,
        cosine_t_max=args.cosine_t_max,
        cosine_eta_min=args.cosine_eta_min,
        early_stop_warmup_epochs=args.early_stop_warmup_epochs,
        early_stop_patience=args.early_stop_patience,
        early_stop_min_delta=args.early_stop_min_delta,
        num_workers=args.num_workers,
        seed=args.seed,
        device=args.device,
        log_interval=args.log_interval,
        max_train_batches=args.max_train_batches,
        max_eval_batches=args.max_eval_batches,
        resume=args.resume,
        test_mode=args.test_mode,
        ema_decay=args.ema_decay,
        ema_warmup_steps=args.ema_warmup_steps,
        tuning_mode=args.tuning_mode,
        skip_test=args.skip_test,
        server_batch_override=args.server_batch_override,
    )
    return data_config, model_config, train_config


def main() -> None:
    args = parser().parse_args()
    args.project_root = str(project_root())
    data_config, model_config, train_config = configs_from_args(args)
    data, metadata = build_experiment(args)
    variant = "retrieved_examples_six_mode" if model_config.use_llm else "retrieved_examples_six_mode_no_llm"
    if not model_config.use_exemplar_prompt:
        variant += "_no_examples"
    if args.disable_speckle:
        variant += "_no_speckle"
    if train_config.test_mode:
        variant += "_test_only"
    run_name = args.run_name or f"{args.task}_v21_{variant}_seed{args.seed}"
    if args.evaluate_checkpoint is not None:
        evaluate_selected_experiment(
            run_name,
            args.output_root / run_name,
            args.evaluate_checkpoint,
            data,
            data_config,
            model_config,
            train_config,
            metadata,
        )
        return
    train_experiment(
        run_name,
        args.output_root / run_name,
        data,
        data_config,
        model_config,
        train_config,
        metadata,
    )


if __name__ == "__main__":
    main()

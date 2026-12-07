from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Tuple


@dataclass
class DataConfig:
    context_len: int = 64
    label_len: int = 64
    pred_len: int = 64
    train_stride: int = 10
    predict_stride: int = 10
    scaler_type: str = "minmax"

    def validate(self) -> None:
        if (self.context_len, self.label_len, self.pred_len) != (64, 64, 64):
            raise ValueError("V21 is fixed to seq/label/pred = 64/64/64")
        if (self.train_stride, self.predict_stride) != (10, 10):
            raise ValueError("V21 inherits the registered LSTM 10/10 stride protocol")
        if self.scaler_type != "minmax":
            raise ValueError("V21 inherits the registered LSTM MinMax target scale")


@dataclass
class ModelConfig:
    context_len: int = 64
    pred_len: int = 64
    d_model: int = 160
    dropout: float = 0.10
    patch_len: int = 8
    patch_stride: int = 8
    time_channel_dim: int = 23
    physical_feature_dim: int = 68
    anchor_dynamics_dim: int = 8
    metadata_dim: int = 14
    metadata_dropout: float = 0.20
    numeric_token_dim: int = 160
    forecast_basis_dim: int = 6
    texture_log_limit: float = 0.60
    texture_scales: Tuple[int, ...] = (2, 4, 8, 16, 32)
    complex_lags: Tuple[int, ...] = (1, 2, 4, 8, 16, 32)
    reprogramming_rank: int = 160
    speckle_covariance_shrinkage: float = 0.10
    speckle_texture_scale: int = 32
    enable_speckle: bool = True
    llm_path: str = ""
    llm_layers: int = 12
    llm_prompt_max_tokens: int = 48
    use_llm: bool = True
    test_mode: bool = False
    task_adapter_rank: int = 32
    condition_adapter_rank: int = 8
    condition_adapter_scale: float = 0.10
    prompt_delta_scale: float = 0.0
    prompt_tuning: bool = False
    use_exemplar_prompt: bool = True
    exemplar_count: int = 2
    exemplar_bank_size: int = 256
    coefficient_scale_floor_ratio: float = 0.10
    # The V16/V17 audit proved all downstream I/Q features are global-phase invariant.
    phase_augmentation_prob: float = 0.0
    query_count: int = 4
    output_shrinkage: float = 0.43
    target_basis_mean_scale: float = 1.0
    target_mean_fit_samples: int = 8192
    tuning_mode: bool = False

    def validate(self) -> None:
        if (self.context_len, self.pred_len) != (64, 64):
            raise ValueError("V21 is fixed to 64 history -> 64 amplitude forecast")
        if self.d_model != 160:
            raise ValueError("V21 tuning keeps d_model=160 fixed")
        if self.tuning_mode:
            if not 0.0 <= self.dropout <= 0.50:
                raise ValueError("V21 tuning dropout must be in [0, 0.5]")
        elif abs(self.dropout - 0.10) > 1e-12:
            raise ValueError("d_model=160 and dropout=0.1 match V12 and the registered LSTM")
        if self.patch_len != 8 or self.patch_stride != 8:
            raise ValueError("V21 inherits eight non-overlapping 8-point history blocks")
        if self.time_channel_dim != 23 or self.physical_feature_dim != 68:
            raise ValueError("V21 uses 23 temporal channels and 60 global plus 8 anchor-dynamics features")
        if self.anchor_dynamics_dim != 8:
            raise ValueError("V21 fixes the explicit anchor-dynamics token at 8 features")
        if self.metadata_dim != 14:
            raise ValueError("metadata_dim must match the inherited independent data adapter")
        if self.numeric_token_dim != 160:
            raise ValueError("V21 uses 160-dimensional structured numeric tokens")
        if self.forecast_basis_dim != 6:
            raise ValueError("V21 uses six audited low-dimensional forecast modes")
        if abs(self.texture_log_limit - 0.60) > 1e-12:
            raise ValueError("V21 inherits the bounded log-response limit at 0.60")
        if self.texture_scales != (2, 4, 8, 16, 32):
            raise ValueError("V21 texture scales must match the train-only I/Q audit")
        if self.complex_lags != (1, 2, 4, 8, 16, 32):
            raise ValueError("V21 complex lags must match the train-only I/Q audit")
        if not 0.0 <= self.metadata_dropout <= 1.0:
            raise ValueError("metadata_dropout must be in [0, 1]")
        if self.reprogramming_rank != self.numeric_token_dim:
            raise ValueError("V21 uses a full-rank 160-dimensional numeric reprogramming map")
        if abs(self.speckle_covariance_shrinkage - 0.10) > 1e-12:
            raise ValueError("V21 inherits Wiener Toeplitz covariance shrinkage at 0.10")
        if self.speckle_texture_scale != 32:
            raise ValueError("V21 inherits causal speckle texture separation at EMA32")
        if not isinstance(self.enable_speckle, bool):
            raise ValueError("enable_speckle must be boolean")
        if not 1 <= self.llm_layers <= 12:
            raise ValueError("llm_layers must be in [1, 12]")
        if self.llm_layers != 12 and not self.test_mode:
            raise ValueError("formal V21 uses all 12 fully frozen GPT-2 layers")
        if self.task_adapter_rank <= 0 or self.task_adapter_rank >= self.numeric_token_dim:
            raise ValueError("task_adapter_rank must be a positive bottleneck below numeric_token_dim")
        if self.condition_adapter_rank != 8:
            raise ValueError("V21 fixes the shared metadata-conditioned token adapter at rank 8")
        if abs(self.condition_adapter_scale - 0.10) > 1e-12:
            raise ValueError("V21 bounds metadata-conditioned token modulation at 0.10")
        if self.prompt_delta_scale != 0.0 or self.prompt_tuning:
            raise ValueError("V21 uses a fixed physical prompt without trainable prompt residuals")
        if not isinstance(self.use_exemplar_prompt, bool):
            raise ValueError("use_exemplar_prompt must be boolean")
        if self.exemplar_count != 2:
            raise ValueError("V21 uses exactly two retrieved in-context examples")
        if self.exemplar_bank_size != 256:
            raise ValueError("V21 uses a fixed 256-window training-only exemplar bank")
        if abs(self.coefficient_scale_floor_ratio - 0.10) > 1e-12:
            raise ValueError("V21 floors coefficient scales at 10% of the largest train-only scale")
        if self.phase_augmentation_prob != 0.0:
            raise ValueError("V21 keeps the mathematically redundant global-phase augmentation disabled")
        if self.query_count != 4:
            raise ValueError("V21 uses four role-specific forecast queries")
        if self.tuning_mode:
            if not 0.0 < self.output_shrinkage <= 1.0:
                raise ValueError("V21 tuning output_shrinkage must be in (0, 1]")
        elif abs(self.output_shrinkage - 0.43) > 1e-12:
            raise ValueError("V21 fixes output shrinkage at the V17 full-validation audited value 0.43")
        if self.target_basis_mean_scale != 1.0:
            raise ValueError("V21 retains the uniformly sampled training target mean prior")
        if self.target_mean_fit_samples != 8192:
            raise ValueError("V21 fits the target mean from 8192 uniformly spaced training windows")


@dataclass
class TrainConfig:
    epochs: int = 100
    batch_size: int = 32
    eval_batch_size: int = 32
    learning_rate: float = 1e-3
    weight_decay: float = 0.0
    coefficient_loss_weight: float = 5e-4
    adapter_regularization_weight: float = 1e-4
    group_balanced_mse: bool = True
    gradient_clip: float = 1.0
    cosine_t_max: int = 30
    cosine_eta_min: float = 5e-5
    early_stop_warmup_epochs: int = 20
    early_stop_patience: int = 10
    early_stop_min_delta: float = 1e-6
    num_workers: int = 0
    seed: int = 2026
    device: str = "cuda"
    log_interval: int = 100
    max_train_batches: int = 0
    max_eval_batches: int = 0
    resume: bool = False
    test_mode: bool = False
    ema_decay: float = 0.9995
    ema_warmup_steps: int = 200
    tuning_mode: bool = False
    skip_test: bool = False
    server_batch_override: bool = False

    def validate(self) -> None:
        if self.server_batch_override and (self.batch_size, self.eval_batch_size) != (62, 62):
            raise ValueError("V21 server_batch_override is profiled specifically for batch/eval batch 62")
        expected = {
            "batch_size": (self.batch_size, 32),
            "eval_batch_size": (self.eval_batch_size, 32),
            "gradient_clip": (self.gradient_clip, 1.0),
            "cosine_t_max": (self.cosine_t_max, 30),
            "cosine_eta_min": (self.cosine_eta_min, 5e-5),
            "early_stop_warmup_epochs": (self.early_stop_warmup_epochs, 20),
            "early_stop_patience": (self.early_stop_patience, 10),
            "early_stop_min_delta": (self.early_stop_min_delta, 1e-6),
            "num_workers": (self.num_workers, 0),
        }
        mismatches = [
            f"{name}={actual!r} (V12/LSTM={target!r})"
            for name, (actual, target) in expected.items()
            if actual != target
            and not (self.server_batch_override and name in {"batch_size", "eval_batch_size"})
        ]
        limited = bool(self.max_train_batches or self.max_eval_batches)
        if self.tuning_mode:
            if mismatches:
                raise ValueError(
                    "V21 tuning keeps the fixed V21 protocol: " + ", ".join(mismatches)
                )
            if not 1 <= self.epochs <= 100:
                raise ValueError("V21 tuning epochs must be in [1, 100]")
            if not 1e-5 <= self.learning_rate <= 5e-3:
                raise ValueError("V21 tuning learning_rate must be in [1e-5, 5e-3]")
            if not 0.0 <= self.weight_decay <= 1e-2:
                raise ValueError("V21 tuning weight_decay must be in [0, 1e-2]")
            if (self.epochs < 100 or limited) and not self.skip_test:
                raise ValueError("reduced-budget V21 tuning candidates must skip test")
        elif not self.test_mode:
            formal_expected = {
                "epochs": (self.epochs, 100),
                "learning_rate": (self.learning_rate, 1e-3),
                "weight_decay": (self.weight_decay, 0.0),
            }
            formal_mismatches = [
                f"{name}={actual!r} (V12/LSTM={target!r})"
                for name, (actual, target) in formal_expected.items()
                if actual != target
            ]
            all_mismatches = mismatches + formal_mismatches
            if all_mismatches or limited:
                detail = ", ".join(all_mismatches) if all_mismatches else "limited batch counts"
                raise ValueError("formal V21 hyperparameters must match the fixed V21 protocol: " + detail)
        if self.test_mode and not (self.max_train_batches > 0 and self.max_eval_batches > 0):
            raise ValueError("V21 test_mode requires positive max_train_batches and max_eval_batches")
        if not 0.0 < self.ema_decay < 1.0:
            raise ValueError("ema_decay must be in (0, 1)")
        if abs(self.coefficient_loss_weight - 5e-4) > 1e-12:
            raise ValueError("V21 fixes train-whitened six-mode supervision weight at 5e-4")
        if abs(self.adapter_regularization_weight - 1e-4) > 1e-12:
            raise ValueError("V21 fixes the new-adapter trust-region weight at 1e-4")
        if not self.group_balanced_mse:
            raise ValueError("V21 trains with source-group-balanced amplitude MSE")
        if self.tuning_mode:
            if not 1 <= self.ema_warmup_steps <= 5000:
                raise ValueError("V21 tuning ema_warmup_steps must be in [1, 5000]")
        elif self.ema_warmup_steps != 200:
            raise ValueError("V21 uses a 200-step EMA decay warmup")
        if self.skip_test and not self.tuning_mode:
            raise ValueError("skip_test is only available for explicit V21 tuning runs")


def dataclass_dict(*items: Any) -> Dict[str, Any]:
    return {item.__class__.__name__: asdict(item) for item in items}


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]

import argparse
import random
import re
from importlib import import_module

from configs._base import SMALL_LLM_MODEL_DEFAULTS
from configs.datasets.default import CONFIG as DEFAULT_DATASET_CONFIG


CORE_DEFAULTS = {
    "task_name": "long_term_forecast",
    "model": "AR",
    "seed": 2026,
}

BASE_DEFAULTS = {
    **CORE_DEFAULTS,
    **dict(DEFAULT_DATASET_CONFIG),
    "model_id": "",
    "model_comment": "",
    "seq_len": 512,
    "label_len": 48,
    "pred_len": 96,

    # "seq_len": 512,
    # "label_len": 96,
    # "pred_len": 192,
    #
    # "seq_len": 512,
    # "label_len": 96,
    # "pred_len": 336,
    #
    # "seq_len": 512,
    # "label_len": 96,
    # "pred_len": 720,

    "use_prediction_as_input": 0,
    "predict_stride": 1,
    "enc_in": 7,
    "dec_in": 7,
    "c_out": 7,
    "d_model": 16,
    "n_heads": 8,
    "e_layers": 2,
    "d_layers": 1,
    "d_ff": 32,
    "moving_avg": 25,
    "factor": 1,
    "dropout": 0.1,
    "embed": "timeF",
    "activation": "gelu",
    "output_attention": False,
    "patch_len": 16,
    "stride": 8,
    "prompt_domain": 0,
    "llm_model": "LLAMA",
    "llm_model_path": "",
    "minimind_model_path": "samz/minimind-pretrain",
    "llm_dim": 4096,
    "llm_layers": 6,
    "use_norm": 1,
    "down_sampling_window": 2,
    "down_sampling_layers": 2,
    "down_sampling_method": "avg",
    "channel_independence": 0,
    "decomp_method": "moving_avg",
    "top_k": 5,
    # SeaAnchorLLM support was removed with models/SeaAnchorLLM.py.
    # "anchor_tokens": "<AMP>,<SKEW>,<KURT>,<ACF>,<DOPPLER>",
    "llm_adapter": "reprogramming",
    "adapter_dropout": 0.1,
    "adapter_hidden_dim": 128,
    "use_llm_patch_tokens": 1,
    "seatwin_fusion": "gate",
    "seatwin_use_semantic": 1,
    "seatwin_prompt": "",
    "llm_output_head": "flatten",
    "head_dropout": 0.1,
    "spectral_basis_frequencies": 16,
    "target_idx": -1,
    "num_workers": 0,
    "itr": 1,
    "train_epochs": 6,
    "batch_size": 32,
    "eval_batch_size": 8,
    "learning_rate": 0.0001,
    "weight_decay": 0.005,
    "early_stop_patience": 0,
    "early_stop_min_delta": 0.0,
    "early_stop_warmup_epochs": 0,
    "pct_start": 0.2,
    "log_interval": 20,
    "save_log": 1,
    "resume": 1,
    "output_dir": "./outputs",
    "full_curve_interval": 1,
    "save_full_curve_fig": 1,
    "full_curve_max_points": 0,
    "full_curve_inverse": 0,
    "full_curve_test_horizon_indices": "0,31,63,127,255,511",
    "train_stride": 1,
    "skip_test": 0,
    "external_eval_use_train_scaler": 0,
    "external_val_data": "",
    "external_val_root_path": "",
    "external_val_data_path": "",
    "external_val_flag": "val",
    "external_val_split_mode": "all",
    "external_val_features": "",
    "external_val_target": "",
    "external_val_range_bins": "",
    "external_val_sea_states": "",
    "external_val_exclude_sea_states": "",
    "external_val_source_files": "",
    "external_val_exclude_source_files": "",
    "external_test_data": "",
    "external_test_root_path": "",
    "external_test_data_path": "",
    "external_test_flag": "test",
    "external_test_split_mode": "all",
    "external_test_features": "",
    "external_test_target": "",
    "external_test_range_bins": "",
    "external_test_sea_states": "",
    "external_test_exclude_sea_states": "",
    "external_test_source_files": "",
    "external_test_exclude_source_files": "",
    "ipix_range_bins": "",
    "ipix_split_mode": "time",
    "ipix_split_seed": 2026,
    "radar_journal_split_mode": "time",
    "radar_journal_split_seed": 2026,
    "radar_journal_sea_states": "",
    "radar_journal_exclude_sea_states": "",
    "radar_journal_source_files": "",
    "radar_journal_exclude_source_files": "",
    "radar_journal_recursive_data": 0,
    "radar_task_name": "",
    "radar_task_prompt": "",
    "radar_task_split_unit": "",
    "radar_task_generalization": "",
    **SMALL_LLM_MODEL_DEFAULTS,
    "lradj": "COS",
    "seasonal_patterns": "Monthly",
}

def _normalize_config_token(name):
    return "".join(ch for ch in str(name or "").lower() if ch.isalnum())


def _load_config_module(module_prefix, name):
    module_name = _normalize_config_token(name)
    if not module_name:
        return {}
    try:
        module = import_module(f"{module_prefix}.{module_name}")
    except ModuleNotFoundError:
        return {}
    config = getattr(module, "CONFIG", {})
    return dict(config) if isinstance(config, dict) else {}


def _merged_defaults(*sections, overrides=None):
    merged = {}
    for section in sections:
        merged.update(section)
    if overrides:
        merged.update(overrides)
    return merged


def _default(defaults, name):
    return defaults[name]


def _slug_token(text, fallback):
    cleaned = "".join(ch if str(ch).isalnum() else "_" for ch in str(text or "").strip())
    cleaned = cleaned.strip("_")
    return cleaned or fallback


VISIBLE_ARG_NAMES = {
    "task_name",
    "model_id",
    "model_comment",
    "model",
    "seed",
    "data",
    "root_path",
    "data_path",
    "features",
    "target",
    "scale",
    "freq",
    "seq_len",
    "label_len",
    "pred_len",
    "use_prediction_as_input",
    "predict_stride",
    "batch_size",
    "eval_batch_size",
    "train_epochs",
    "learning_rate",
    "weight_decay",
    "lradj",
    "resume",
    "output_dir",
    "save_full_curve_fig",
    "llm_model",
    "llm_model_path",
    "itr",
    "num_workers",
}


def _arg_help(name, text):
    return text if name in VISIBLE_ARG_NAMES else argparse.SUPPRESS


NUMBER_TOKEN_RE = re.compile(r"^-?\d+(\.\d+)?$")


def apply_defaults_to_args(args, defaults, raw_args=None, overwrite_existing=True):
    for key, value in defaults.items():
        if _cli_has(raw_args, key):
            continue
        if overwrite_existing or not hasattr(args, key):
            setattr(args, key, value)
    return args


def normalize_model_name(model_name):
    return _normalize_config_token(model_name)


def get_dataset_config_defaults(data_name):
    module_name = normalize_model_name(data_name)
    if module_name in {"", "default"}:
        return dict(DEFAULT_DATASET_CONFIG)
    defaults = _load_config_module("configs.datasets", module_name)
    return defaults or {}


def get_model_config_defaults(model_name):
    return _load_config_module("configs.models", normalize_model_name(model_name))


def add_cli_args(parser, defaults, model_help):
    group = parser.add_argument_group("basic config")
    group.add_argument("--task_name", type=str, default=_default(defaults, "task_name"), help="task name")
    group.add_argument("--model_id", type=str, default=_default(defaults, "model_id"), help="model id")
    group.add_argument("--model_comment", type=str, default=_default(defaults, "model_comment"),
                       help="prefix when saving test results")
    group.add_argument("--model", type=str, default=_default(defaults, "model"), help=model_help)
    group.add_argument("--seed", type=int, default=_default(defaults, "seed"), help="random seed")

    group = parser.add_argument_group("data loader")
    group.add_argument("--data", type=str, default=_default(defaults, "data"), help="dataset type")
    group.add_argument("--root_path", type=str, default=_default(defaults, "root_path"), help="root path of the data file")
    group.add_argument("--data_path", type=str, default=_default(defaults, "data_path"), help="data file")
    group.add_argument("--features", type=str, default=_default(defaults, "features"),
                       help="forecasting task, options:[M, S, MS]")
    group.add_argument("--target", type=str, default=_default(defaults, "target"), help="target feature in S or MS task")
    group.add_argument("--scale", type=int, default=_default(defaults, "scale"),
                       help="1: standardize selected data columns; 0: keep original scale")
    group.add_argument("--freq", type=str, default=_default(defaults, "freq"),
                       help="freq for time features encoding")

    group = parser.add_argument_group("forecasting task")
    group.add_argument("--seq_len", type=int, default=_default(defaults, "seq_len"), help="input sequence length")
    group.add_argument("--label_len", type=int, default=_default(defaults, "label_len"), help="start token length")
    group.add_argument("--pred_len", type=int, default=_default(defaults, "pred_len"), help="prediction sequence length")
    group.add_argument("--use_prediction_as_input", type=int, default=_default(defaults, "use_prediction_as_input"),
                       help="1: feed predictions back into the input window during validation/test; 0: use observed windows only")
    group.add_argument("--predict_stride", type=int, default=_default(defaults, "predict_stride"),
                       help="sliding-window stride used by validation/test prediction windows")

    group = parser.add_argument_group("model define")
    group.add_argument("--llm_model", type=str, default=_default(defaults, "llm_model"), help="LLM model")
    group.add_argument("--llm_model_path", type=str, default=_default(defaults, "llm_model_path"),
                       help="local path or HuggingFace id for the selected LLM backbone")

    group = parser.add_argument_group("optimization")
    group.add_argument("--num_workers", type=int, default=_default(defaults, "num_workers"), help="data loader num workers")
    group.add_argument("--itr", type=int, default=_default(defaults, "itr"), help="experiments times")
    group.add_argument("--train_epochs", type=int, default=_default(defaults, "train_epochs"), help="train epochs")
    group.add_argument("--batch_size", type=int, default=_default(defaults, "batch_size"), help="batch size of train input data")
    group.add_argument("--eval_batch_size", type=int, default=_default(defaults, "eval_batch_size"),
                       help="batch size of model evaluation")
    group.add_argument("--learning_rate", type=float, default=_default(defaults, "learning_rate"),
                       help="optimizer learning rate")
    group.add_argument("--weight_decay", type=float, default=_default(defaults, "weight_decay"),
                       help="optimizer weight decay")
    group.add_argument("--early_stop_patience", type=int, default=_default(defaults, "early_stop_patience"),
                       help="stop after this many monitored epochs without sufficient validation improvement; 0 disables")
    group.add_argument("--early_stop_min_delta", type=float, default=_default(defaults, "early_stop_min_delta"),
                       help="minimum validation MSE decrease counted as an early-stopping improvement")
    group.add_argument("--early_stop_warmup_epochs", type=int,
                       default=_default(defaults, "early_stop_warmup_epochs"),
                       help="number of initial epochs excluded from the early-stopping patience counter")
    group.add_argument("--lradj", type=str, default=_default(defaults, "lradj"), help="adjust learning rate")
    group.add_argument("--resume", type=int, default=_default(defaults, "resume"),
                       help="1: resume from checkpoints/training_state.pt when available; 0: start training from scratch")
    group.add_argument("--output_dir", type=str, default=_default(defaults, "output_dir"),
                       help="root directory for per-experiment result folders containing logs, prediction figures, metrics, and checkpoints")
    group.add_argument("--save_full_curve_fig", type=int, default=_default(defaults, "save_full_curve_fig"),
                       help="save full validation/test sequence prediction curves")
    group.add_argument("--full_curve_inverse", type=int, default=_default(defaults, "full_curve_inverse"),
                       help="1: inverse-transform full-curve outputs; 0: keep normalized scale")
    group.add_argument("--full_curve_test_horizon_indices", type=str,
                       default=_default(defaults, "full_curve_test_horizon_indices"),
                       help="comma-separated zero-based test horizon indices for final full-curve summaries")


def build_main_parser(defaults=None):
    defaults = _merged_defaults(BASE_DEFAULTS, overrides=defaults)
    parser = argparse.ArgumentParser(description="Time-LLM")
    add_cli_args(
        parser,
        defaults,
        # SeaAnchorLLM support was removed with models/SeaAnchorLLM.py.
        # "model name, options: [Autoformer, iTransformer, TimeMixer, TimeXer, DLinear, TimeLLM, AutoTimes, S2IPLLM, TimeCMA, SeaAnchorLLM, SeaTwinLLM, LSTM, AR]",
        "model name, options: [Autoformer, iTransformer, TimeMixer, TimeXer, DLinear, TimeLLM, AutoTimes, S2IPLLM, TimeCMA, SeaTwinLLM, LSTM, AR]",
    )
    return parser


def _cli_has(raw_args, name):
    if raw_args is None:
        return False
    prefix = f"--{name}="
    flag = f"--{name}"
    return any(item == flag or str(item).startswith(prefix) for item in raw_args)


def _infer_value_type(raw_value):
    text = str(raw_value).strip()
    lowered = text.lower()
    if lowered in {"true", "false"}:
        return lowered == "true"
    if NUMBER_TOKEN_RE.match(text):
        if "." in text:
            try:
                return float(text)
            except ValueError:
                return text
        try:
            return int(text)
        except ValueError:
            return text
    return raw_value


def _coerce_override_value(key, raw_value, reference_map):
    if raw_value is True:
        return True

    if key in reference_map:
        reference = reference_map[key]
        if isinstance(reference, bool):
            return str(raw_value).strip().lower() not in {"0", "false", "no", "off"}
        if isinstance(reference, int) and not isinstance(reference, bool):
            return int(raw_value)
        if isinstance(reference, float):
            return float(raw_value)
        if reference is None:
            return _infer_value_type(raw_value)
        return str(raw_value)

    return _infer_value_type(raw_value)


def parse_unknown_cli_overrides(unknown_args, reference_map):
    overrides = {}
    idx = 0
    while idx < len(unknown_args):
        token = str(unknown_args[idx])
        if not token.startswith("--"):
            raise ValueError(f"Unexpected extra argument token: {token}")

        item = token[2:]
        if "=" in item:
            key, raw_value = item.split("=", 1)
            idx += 1
        else:
            key = item
            next_is_value = (
                idx + 1 < len(unknown_args)
                and (
                    not str(unknown_args[idx + 1]).startswith("--")
                    or NUMBER_TOKEN_RE.match(str(unknown_args[idx + 1]).strip())
                )
            )
            if next_is_value:
                raw_value = unknown_args[idx + 1]
                idx += 2
            else:
                raw_value = True
                idx += 1
        normalized_key = key.replace("-", "_")
        if normalized_key not in reference_map:
            raise ValueError(f"Unknown extra argument: --{key}")
        overrides[normalized_key] = _coerce_override_value(normalized_key, raw_value, reference_map)
    return overrides


def apply_main_model_defaults(args, raw_args=None):
    args = apply_defaults_to_args(args, BASE_DEFAULTS, raw_args=raw_args, overwrite_existing=False)

    model_defaults = get_model_config_defaults(getattr(args, "model", ""))
    explicit_data = _cli_has(raw_args, "data")
    model_dataset = model_defaults.get("data")
    dataset_name = getattr(args, "data", None)
    if not explicit_data and model_dataset:
        dataset_name = model_dataset
    dataset_defaults = get_dataset_config_defaults(dataset_name)
    if explicit_data and model_dataset and _normalize_config_token(getattr(args, "data", None)) != _normalize_config_token(model_dataset):
        defaults = _merged_defaults(model_defaults, dataset_defaults)
    else:
        defaults = _merged_defaults(dataset_defaults, overrides=model_defaults)
    if not defaults:
        return args

    return apply_defaults_to_args(args, defaults, raw_args=raw_args, overwrite_existing=True)


def finalize_main_args(args):
    if not str(getattr(args, "model_id", "")).strip():
        args.model_id = f"{_slug_token(getattr(args, 'data', ''), 'data')}_{_slug_token(getattr(args, 'model', ''), 'model')}"

    if not str(getattr(args, "model_comment", "")).strip():
        args.model_comment = _slug_token(getattr(args, "model", ""), "run").lower()

    args.seq_len = int(args.seq_len)
    args.label_len = int(args.label_len)
    args.pred_len = int(args.pred_len)
    args.use_prediction_as_input = int(getattr(args, "use_prediction_as_input", 0))
    args.predict_stride = int(getattr(args, "predict_stride", 1))
    args.early_stop_patience = int(getattr(args, "early_stop_patience", 0))
    args.early_stop_min_delta = float(getattr(args, "early_stop_min_delta", 0.0))
    args.early_stop_warmup_epochs = int(getattr(args, "early_stop_warmup_epochs", 0))
    if args.seq_len <= 0 or args.label_len <= 0 or args.pred_len <= 0:
        raise ValueError("seq_len, label_len, and pred_len must all be positive integers.")
    if args.label_len > args.seq_len:
        raise ValueError("label_len must be smaller than or equal to seq_len.")
    if args.use_prediction_as_input not in {0, 1}:
        raise ValueError("use_prediction_as_input must be 0 or 1.")
    if args.predict_stride <= 0:
        raise ValueError("predict_stride must be a positive integer.")
    if args.early_stop_patience < 0:
        raise ValueError("early_stop_patience must be greater than or equal to 0.")
    if args.early_stop_min_delta < 0.0:
        raise ValueError("early_stop_min_delta must be greater than or equal to 0.")
    if args.early_stop_warmup_epochs < 0:
        raise ValueError("early_stop_warmup_epochs must be greater than or equal to 0.")
    return args


def parse_main_args(raw_args=None, defaults=None):
    raw_args = list(raw_args or [])
    parser = build_main_parser(defaults=defaults)
    args, unknown_args = parser.parse_known_args(raw_args)
    args = apply_main_model_defaults(args, raw_args)

    reference_map = dict(BASE_DEFAULTS)
    reference_map.update(get_dataset_config_defaults(getattr(args, "data", None)))
    reference_map.update(get_model_config_defaults(getattr(args, "model", None)))
    reference_map.update(vars(args))
    for key, value in parse_unknown_cli_overrides(unknown_args, reference_map).items():
        setattr(args, key, value)

    args = finalize_main_args(args)
    return args


def set_seed(seed):
    import numpy as np
    import torch

    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)


def dict_to_cli_args(config, skip_keys=("name",)):
    args = []
    for key, value in config.items():
        if key in skip_keys:
            continue
        if isinstance(value, bool):
            if value:
                args.append(f"--{key}")
            continue
        args.extend([f"--{key}", str(value)])
    return args

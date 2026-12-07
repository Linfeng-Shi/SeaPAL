import os

os.environ.setdefault('CURL_CA_BUNDLE', '')
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
from accelerate import Accelerator
from torch import nn, optim
from torch.optim import lr_scheduler
from tqdm import tqdm
import sys

from models import (
    Autoformer, DLinear, TimeLLM, AutoTimes, S2IPLLM, TimeCMA,
    LSTM, AR, iTransformer, TimeXer, TimeMixer
)

from data_provider.data_factory import data_provider
import time
import numpy as np
import hashlib
import json
import csv
import re
from copy import deepcopy
from datetime import datetime
import warnings
warnings.filterwarnings("ignore", category=UserWarning, message="pkg_resources is deprecated")

from utils.tools import (
    ValidationBestCheckpoint, adjust_learning_rate, vali, load_content,
    forward_forecast_once, select_future_target,
    get_forecast_horizon, visualize_full_test_curve
)
from utils.config_args import parse_main_args, set_seed

MODEL_BUILDERS = {
    'Autoformer': Autoformer.Model,
    'iTransformer': iTransformer.Model,
    'TimeXer': TimeXer.Model,
    'TimeMixer': TimeMixer.Model,
    'DLinear': DLinear.Model,
    'LSTM': LSTM.Model,
    'AR': AR.Model,
    'TimeLLM': TimeLLM.Model,
    'AutoTimes': AutoTimes.Model,
    'S2IPLLM': S2IPLLM.Model,
    'S2IP-LLM': S2IPLLM.Model,
    'S2IP_LLM': S2IPLLM.Model,
    'TimeCMA': TimeCMA.Model,
}

# SEATWIN_NEW_EXPERIMENT_MODELS = {
#     'SeaTwinLLM_V_FIX',
#     'SeaTwinLLM_V_MS_T',
#     'SeaTwinLLM_V_MS_TS',
#     'SeaTwinLLM_V_MS_P4',
#     'SeaTwinLLM_V_MS_P4G',
#     'SeaTwinLLM_V_MS512_P4G',
# }
#
# SEATWIN_SEGMENTED_LOSS_MODELS = {
#     'SeaTwinLLM_V_MS_T',
#     'SeaTwinLLM_V_MS_TS',
#     'SeaTwinLLM_V_MS_P4',
#     'SeaTwinLLM_V_MS_P4G',
#     'SeaTwinLLM_V_MS512_P4G',
# }


def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable

def format_seconds(seconds):
    seconds = int(max(0, seconds))
    hours, rem = divmod(seconds, 3600)
    mins, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours:02d}:{mins:02d}:{secs:02d}"
    return f"{mins:02d}:{secs:02d}"


def safe_len(obj):
    try:
        return len(obj)
    except Exception:
        return -1


def safe_path_name(text):
    text = str(text)
    for ch in ['\\', '/', ':', '*', '?', '"', '<', '>', '|', ' ', '\t', '\n']:
        text = text.replace(ch, '_')
    return text


def compact_path_name(text, max_len=96):
    safe = safe_path_name(text)
    if len(safe) <= max_len:
        return safe
    digest = hashlib.sha1(safe.encode('utf-8')).hexdigest()[:10]
    return f"{safe[:max_len - 11]}_{digest}"


def dedupe_model_comment(model_comment, model_name, model_id):
    comment = safe_path_name(str(model_comment or "")).strip("_")
    if not comment:
        return ""

    prefixes = [
        safe_path_name(str(model_name or "")).strip("_"),
        safe_path_name(str(model_id or "")).strip("_"),
    ]
    prefixes = [prefix for prefix in prefixes if prefix]
    comment_lower = comment.lower()

    for prefix in sorted(prefixes, key=len, reverse=True):
        prefix_lower = prefix.lower()
        if comment_lower == prefix_lower:
            return ""
        for marker in (prefix + "_", prefix + "-"):
            marker_lower = marker.lower()
            if comment_lower.startswith(marker_lower):
                comment = comment[len(marker):].strip("_-")
                comment_lower = comment.lower()
                break

    return comment


def experiment_output_name(args, setting, max_len=96):
    parts = [
        safe_path_name(getattr(args, 'data', '') or 'data').strip("_"),
        safe_path_name(getattr(args, 'model', '') or 'model').strip("_"),
    ]
    comment = dedupe_model_comment(
        getattr(args, 'model_comment', ''),
        getattr(args, 'model', ''),
        getattr(args, 'model_id', ''),
    )
    if comment:
        parts.append(compact_path_name(comment, max_len=32))

    parts.extend([
        f"sl{args.seq_len}",
        f"ll{args.label_len}",
        f"pl{args.pred_len}",
        f"pi{int(args.use_prediction_as_input)}",
        f"ps{args.predict_stride}",
        hashlib.sha1(setting.encode('utf-8')).hexdigest()[:8],
    ])
    name = "_".join(part for part in parts if part)
    return compact_path_name(name, max_len=max_len)


def experiment_result_dir(args, setting):
    return os.path.join(args.output_dir, experiment_output_name(args, setting, max_len=96))


def checkpoint_output_dir(result_dir):
    return os.path.join(result_dir, "checkpoints")


def training_state_file(checkpoint_dir):
    return os.path.join(checkpoint_dir, "training_state.pt")


def training_state_metadata_file(checkpoint_dir):
    return os.path.join(checkpoint_dir, "training_state.json")


def log_output_file(result_dir):
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    return os.path.join(result_dir, f"train_{timestamp}.log")


def atomic_torch_save(payload, file_path):
    tmp_path = f"{file_path}.tmp"
    torch.save(payload, tmp_path)
    os.replace(tmp_path, file_path)


def atomic_json_save(payload, file_path):
    tmp_path = f"{file_path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
        f.write("\n")
    os.replace(tmp_path, file_path)


class ValidationEarlyStopping:
    def __init__(self, patience=0, min_delta=0.0, warmup_epochs=0):
        self.patience = max(0, int(patience))
        self.min_delta = max(0.0, float(min_delta))
        self.warmup_epochs = max(0, int(warmup_epochs))
        self.best_val_mse = np.inf
        self.bad_epochs = 0
        self.stopped_epoch = 0

    @property
    def enabled(self):
        return self.patience > 0

    def state_dict(self):
        return {
            "patience": self.patience,
            "min_delta": self.min_delta,
            "warmup_epochs": self.warmup_epochs,
            "best_val_mse": float(self.best_val_mse),
            "bad_epochs": int(self.bad_epochs),
            "stopped_epoch": int(self.stopped_epoch),
        }

    def load_state_dict(self, state, fallback_best=np.inf, completed_epochs=0, best_epoch=0):
        if isinstance(state, dict) and state:
            self.best_val_mse = float(state.get("best_val_mse", fallback_best))
            self.bad_epochs = max(0, int(state.get("bad_epochs", 0)))
            self.stopped_epoch = max(0, int(state.get("stopped_epoch", 0)))
            return

        self.best_val_mse = float(fallback_best)
        monitored_start = max(self.warmup_epochs, int(best_epoch))
        self.bad_epochs = max(0, int(completed_epochs) - monitored_start)

    def update(self, val_mse, epoch):
        epoch = int(epoch)
        val_mse = float(val_mse)
        improved = bool(np.isfinite(val_mse) and val_mse < self.best_val_mse - self.min_delta)
        if improved:
            self.best_val_mse = val_mse
            self.bad_epochs = 0
        elif self.enabled and epoch > self.warmup_epochs:
            self.bad_epochs += 1

        should_stop = self.enabled and epoch > self.warmup_epochs and self.bad_epochs >= self.patience
        if should_stop:
            self.stopped_epoch = epoch
        return improved, should_stop


def build_training_state_metadata(args, best_checkpoint, setting, completed_epoch, global_step, train_steps,
                                  final_evaluation_done=False, early_stopping=None):
    metadata = {
        "version": 1,
        "setting": setting,
        "model": str(getattr(args, "model", "")),
        "model_id": str(getattr(args, "model_id", "")),
        "model_comment": str(getattr(args, "model_comment", "")),
        "completed_epochs": int(completed_epoch),
        "train_epochs": int(args.train_epochs),
        "train_steps": int(train_steps),
        "global_step": int(global_step),
        "best_epoch": int(getattr(best_checkpoint, "best_epoch", 0)),
        "best_val_mse": float(getattr(best_checkpoint, "best_val_mse", np.inf)),
        "final_evaluation_done": bool(final_evaluation_done),
        "updated_at": datetime.now().isoformat(timespec="seconds"),
    }
    if early_stopping is not None:
        metadata["early_stopping"] = early_stopping.state_dict()
    return metadata


def save_training_state(args, accelerator, model, optimizer, scheduler, best_checkpoint, checkpoint_dir,
                        completed_epoch, global_step, train_steps, setting, early_stopping=None):
    if not accelerator.is_local_main_process:
        return

    os.makedirs(checkpoint_dir, exist_ok=True)
    metadata = build_training_state_metadata(
        args,
        best_checkpoint,
        setting,
        completed_epoch,
        global_step,
        train_steps,
        final_evaluation_done=False,
        early_stopping=early_stopping,
    )
    unwrapped_model = accelerator.unwrap_model(model)
    state = {
        **metadata,
        "model_state_dict": unwrapped_model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
    }
    atomic_torch_save(state, training_state_file(checkpoint_dir))
    atomic_json_save(metadata, training_state_metadata_file(checkpoint_dir))


EPOCH_SUMMARY_RE = re.compile(r"\[Epoch Summary\]\s+epoch=(\d+)/(\d+)")
BEST_CHECKPOINT_RE = re.compile(r"best_epoch=(\d+)\s+best_val_mse=([0-9.eE+-]+)")


def load_legacy_completed_training_info(checkpoint_dir, train_epochs):
    result_dir = os.path.dirname(checkpoint_dir)
    checkpoint_path = os.path.join(checkpoint_dir, "checkpoint")
    if not os.path.exists(checkpoint_path):
        return None

    max_completed_epoch = 0
    has_run_done = False
    best_epoch = 0
    best_val_mse = np.inf
    try:
        log_names = sorted(name for name in os.listdir(result_dir) if name.startswith("train_") and name.endswith(".log"))
    except OSError:
        return None

    for log_name in log_names:
        log_path = os.path.join(result_dir, log_name)
        try:
            with open(log_path, "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    if "[Run Done]" in line:
                        has_run_done = True
                    epoch_match = EPOCH_SUMMARY_RE.search(line)
                    if epoch_match:
                        max_completed_epoch = max(max_completed_epoch, int(epoch_match.group(1)))
                    best_match = BEST_CHECKPOINT_RE.search(line)
                    if best_match:
                        best_epoch = int(best_match.group(1))
                        best_val_mse = float(best_match.group(2))
        except OSError:
            continue

    if has_run_done and max_completed_epoch >= int(train_epochs):
        return {
            "completed_epochs": int(max_completed_epoch),
            "best_epoch": int(best_epoch),
            "best_val_mse": float(best_val_mse),
        }
    return None


def load_training_state(args, accelerator, model, optimizer, scheduler, best_checkpoint, early_stopping,
                        checkpoint_dir, setting, train_steps, logger):
    if not bool(int(getattr(args, "resume", 1))):
        logger.print("[Resume] disabled by resume=0; starting from scratch.")
        return 0, 0

    state_path = training_state_file(checkpoint_dir)
    if not os.path.exists(state_path):
        legacy_info = load_legacy_completed_training_info(checkpoint_dir, args.train_epochs)
        if legacy_info is not None:
            best_checkpoint.best_epoch = int(legacy_info.get("best_epoch", 0) or 0)
            best_checkpoint.best_val_mse = float(legacy_info.get("best_val_mse", np.inf))
            completed_epochs = min(int(legacy_info["completed_epochs"]), int(args.train_epochs))
            global_step = completed_epochs * max(train_steps, 1)
            logger.print(
                f"[Resume] no training_state.pt found, but legacy logs show completed training; "
                f"skipping training loop and using checkpoint. "
                f"completed_epochs={completed_epochs}/{args.train_epochs} "
                f"best_epoch={best_checkpoint.best_epoch} best_val_mse={best_checkpoint.best_val_mse:.7f}"
            )
            return completed_epochs, global_step
        logger.print("[Resume] no training state found; starting from scratch.")
        return 0, 0

    state = torch.load(state_path, map_location=accelerator.device)
    saved_setting = state.get("setting")
    if saved_setting and saved_setting != setting:
        logger.print(
            f"[Resume] found training state with a different setting; ignoring it. "
            f"state={saved_setting} current={setting}"
        )
        return 0, 0

    unwrapped_model = accelerator.unwrap_model(model)
    unwrapped_model.load_state_dict(state["model_state_dict"])
    if state.get("optimizer_state_dict") is not None:
        optimizer.load_state_dict(state["optimizer_state_dict"])
    if scheduler is not None and state.get("scheduler_state_dict") is not None:
        scheduler.load_state_dict(state["scheduler_state_dict"])

    completed_epochs = int(state.get("completed_epochs", state.get("epoch", 0)) or 0)
    completed_epochs = min(max(completed_epochs, 0), int(args.train_epochs))
    saved_global_step = int(state.get("global_step", completed_epochs * max(train_steps, 1)) or 0)
    best_checkpoint.best_epoch = int(state.get("best_epoch", 0) or 0)
    best_checkpoint.best_val_mse = float(state.get("best_val_mse", np.inf))
    early_stopping.load_state_dict(
        state.get("early_stopping"),
        fallback_best=best_checkpoint.best_val_mse,
        completed_epochs=completed_epochs,
        best_epoch=best_checkpoint.best_epoch,
    )

    if int(state.get("train_steps", train_steps) or train_steps) != int(train_steps):
        logger.print(
            f"[Resume][Warning] train_steps changed from {state.get('train_steps')} to {train_steps}; "
            "optimizer/scheduler state was still restored."
        )

    logger.print(
        f"[Resume] loaded training state from: {os.path.abspath(state_path)} | "
        f"completed_epochs={completed_epochs}/{args.train_epochs} "
        f"global_step={saved_global_step} "
        f"best_epoch={best_checkpoint.best_epoch} best_val_mse={best_checkpoint.best_val_mse:.7f} "
        f"early_stop_bad_epochs={early_stopping.bad_epochs}/{early_stopping.patience}"
    )
    if early_stopping.enabled and early_stopping.stopped_epoch > 0:
        logger.print(
            f"[Resume] early stopping was already triggered at epoch={early_stopping.stopped_epoch}; "
            "skipping additional training."
        )
        return int(args.train_epochs), saved_global_step
    return completed_epochs, saved_global_step


def mark_training_state_final_evaluation_done(args, accelerator, best_checkpoint, checkpoint_dir,
                                              setting, train_steps, global_step):
    if not accelerator.is_local_main_process:
        return

    metadata_path = training_state_metadata_file(checkpoint_dir)
    metadata = {}
    if os.path.exists(metadata_path):
        try:
            with open(metadata_path, "r", encoding="utf-8") as f:
                metadata = json.load(f)
        except (OSError, json.JSONDecodeError):
            metadata = {}

    metadata.update(
        build_training_state_metadata(
            args,
            best_checkpoint,
            setting,
            int(args.train_epochs),
            global_step,
            train_steps,
            final_evaluation_done=True,
        )
    )
    metadata["completed_at"] = datetime.now().isoformat(timespec="seconds")
    os.makedirs(checkpoint_dir, exist_ok=True)
    atomic_json_save(metadata, metadata_path)


def build_run_setting(args, run_idx):
    task_token = safe_path_name(getattr(args, 'radar_task_name', '') or 'none')
    prompt_hash = hashlib.sha1(str(getattr(args, 'radar_task_prompt', '') or '').encode('utf-8')).hexdigest()[:8]
    return (
        f"{args.task_name}_{args.model_id}_{args.model}_{args.data}_ft{args.features}_"
        f"sl{args.seq_len}_ll{args.label_len}_pl{args.pred_len}_"
        f"upi{int(args.use_prediction_as_input)}_ps{args.predict_stride}_"
        f"ei{args.enc_in}_di{args.dec_in}_co{args.c_out}_"
        f"dm{args.d_model}_nh{args.n_heads}_el{args.e_layers}_dl{args.d_layers}_"
        f"df{args.d_ff}_fc{args.factor}_eb{args.embed}_rt{task_token}_ph{prompt_hash}_{run_idx}"
    )


def build_model(args):
    model_builder = MODEL_BUILDERS.get(args.model)
    if model_builder is None:
        raise ValueError(f"Unsupported model: {args.model}")
    return model_builder(args).float()


# def is_new_seatwin_experiment(model_name):
#     return str(model_name) in SEATWIN_NEW_EXPERIMENT_MODELS
#
#
# def uses_seatwin_segmented_loss(model_name):
#     return str(model_name) in SEATWIN_SEGMENTED_LOSS_MODELS


def segment_mse_loss(outputs, target_y, start, end):
    horizon = int(outputs.shape[1])
    start = min(max(int(start), 0), horizon)
    end = min(max(int(end), 0), horizon)
    if end <= start:
        return outputs.new_tensor(0.0)
    return torch.mean((outputs[:, start:end, :] - target_y[:, start:end, :]) ** 2)


def _get_model_attr(model, name, default=None):
    if model is None:
        return default
    if hasattr(model, name):
        return getattr(model, name)
    module = getattr(model, "module", None)
    if module is not None and hasattr(module, name):
        return getattr(module, name)
    return default


def compute_training_loss(args, outputs, target_y, criterion, model=None):
    main_loss = criterion(outputs, target_y)
    segment_metrics = {}
    # if uses_seatwin_segmented_loss(getattr(args, "model", "")):
    #     short_loss = segment_mse_loss(outputs, target_y, 0, 30)
    #     mid_loss = segment_mse_loss(outputs, target_y, 30, 100)
    #     long_loss = segment_mse_loss(outputs, target_y, 100, 192)
    #     loss = main_loss + 0.5 * short_loss + 0.3 * mid_loss + 0.2 * long_loss
    #     segment_metrics = {
    #         "short": short_loss.detach(),
    #         "mid": mid_loss.detach(),
    #         "long": long_loss.detach(),
    #     }
    # else:
    loss = main_loss
    aux_loss = _get_model_attr(model, "last_aux_loss", None)
    if aux_loss is not None:
        loss = loss + aux_loss
    return loss, main_loss, segment_metrics


def format_segment_metrics(segment_metrics):
    if not segment_metrics:
        return ""
    ordered = [
        ("mse_1_5", "mse@1-5"),
        ("mse_10_30", "mse@10-30"),
        ("mse_31_100", "mse@31-100"),
        ("mse_100_192", "mse@100-192"),
    ]
    parts = []
    for key, label in ordered:
        if key in segment_metrics:
            parts.append(f"{label}={float(segment_metrics[key]):.7f}")
    return " ".join(parts)


class TrainingLogger:
    def __init__(self, accelerator, log_file=None):
        self.accelerator = accelerator
        self.log_file = log_file
        self.enabled = bool(log_file) and accelerator.is_local_main_process
        if self.enabled:
            os.makedirs(os.path.dirname(log_file), exist_ok=True)
            with open(log_file, 'a', encoding='utf-8') as f:
                f.write("\n" + "=" * 100 + "\n")
                f.write(f"Log started at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write("=" * 100 + "\n")

    def __getattr__(self, name):
        return getattr(self.accelerator, name)

    def print(self, *args, sep=' ', end='\n'):
        message = sep.join(str(arg) for arg in args)
        self.accelerator.print(message, end=end)
        if self.enabled:
            with open(self.log_file, 'a', encoding='utf-8') as f:
                f.write(message + end)


def safe_loader_len(loader):
    if loader is None:
        return "disabled"
    try:
        return str(len(loader))
    except Exception:
        return "unknown"


def maybe_override_arg(target_args, source_args, source_name, target_name, empty_values=("", None)):
    if not hasattr(source_args, source_name):
        return
    value = getattr(source_args, source_name)
    if value in empty_values:
        return
    setattr(target_args, target_name, value)


def build_external_eval_args(args, prefix, train_data):
    data_name = str(getattr(args, f"external_{prefix}_data", "") or "").strip()
    if not data_name:
        return None

    ext_args = deepcopy(args)
    ext_args.data = data_name
    maybe_override_arg(ext_args, args, f"external_{prefix}_root_path", "root_path")
    maybe_override_arg(ext_args, args, f"external_{prefix}_data_path", "data_path")
    maybe_override_arg(ext_args, args, f"external_{prefix}_features", "features")
    maybe_override_arg(ext_args, args, f"external_{prefix}_target", "target")

    split_mode = str(getattr(args, f"external_{prefix}_split_mode", "all") or "all").strip().lower()
    range_bins = str(getattr(args, f"external_{prefix}_range_bins", "") or "").strip()
    if ext_args.data == "RadarJournal":
        ext_args.radar_journal_split_mode = split_mode
        if range_bins:
            ext_args.radar_journal_range_bins = range_bins
        maybe_override_arg(ext_args, args, f"external_{prefix}_sea_states", "radar_journal_sea_states")
        maybe_override_arg(ext_args, args, f"external_{prefix}_exclude_sea_states", "radar_journal_exclude_sea_states")
        maybe_override_arg(ext_args, args, f"external_{prefix}_source_files", "radar_journal_source_files")
        maybe_override_arg(
            ext_args,
            args,
            f"external_{prefix}_exclude_source_files",
            "radar_journal_exclude_source_files",
        )
    elif ext_args.data == "IPIX":
        ext_args.ipix_split_mode = split_mode
        if range_bins:
            ext_args.ipix_range_bins = range_bins
    else:
        raise ValueError(f"Unsupported external_{prefix}_data={ext_args.data!r}.")

    if bool(int(getattr(args, "external_eval_use_train_scaler", 1))) and hasattr(train_data, "get_scaler_state"):
        ext_args.shared_scaler_state = train_data.get_scaler_state()
    return ext_args


def build_eval_loader(args, prefix, train_data):
    ext_args = build_external_eval_args(args, prefix, train_data)
    if ext_args is None:
        return None, None, None
    flag = str(getattr(args, f"external_{prefix}_flag", prefix) or prefix).strip().lower()
    data, loader = data_provider(ext_args, flag)
    return data, loader, ext_args


def build_test_loader(args, train_data):
    external_test_data, external_test_loader, external_test_args = build_eval_loader(args, "test", train_data)
    if external_test_loader is not None:
        return external_test_data, external_test_loader, external_test_args

    test_data, test_loader = data_provider(args, 'test')
    return test_data, test_loader, external_test_args


def assert_eval_compatible(train_data, eval_data, label):
    if eval_data is None:
        return
    train_enc = getattr(train_data, "enc_in", None)
    eval_enc = getattr(eval_data, "enc_in", None)
    if train_enc is not None and eval_enc is not None and int(train_enc) != int(eval_enc):
        raise ValueError(f"{label} enc_in={eval_enc} does not match train enc_in={train_enc}.")
    train_out = getattr(train_data, "output_dim", None)
    eval_out = getattr(eval_data, "output_dim", None)
    if train_out is not None and eval_out is not None and int(train_out) != int(eval_out):
        raise ValueError(f"{label} output_dim={eval_out} does not match train output_dim={train_out}.")


def parse_horizon_indices(value):
    text = str(value or "").strip()
    if not text:
        return []
    for sep in [";", "|", " "]:
        text = text.replace(sep, ",")
    indices = []
    seen = set()
    for token in text.split(","):
        token = token.strip()
        if not token:
            continue
        idx = int(token)
        if idx < 0:
            raise ValueError(f"full_curve_test_horizon_indices must be non-negative, got {idx}.")
        if idx not in seen:
            indices.append(idx)
            seen.add(idx)
    return indices


def full_curve_path_map(paths):
    result = {
        "curve_png": "",
        "analysis_png": "",
        "curve_csv": "",
        "metrics_json": "",
        "analysis_txt": "",
    }
    for path in paths:
        name = os.path.basename(path)
        if name.endswith("_full_curve_analysis.png"):
            result["analysis_png"] = path
        elif name.endswith("_full_curve.png"):
            result["curve_png"] = path
        elif name.endswith("_full_curve.csv"):
            result["curve_csv"] = path
        elif name.endswith("_full_curve_metrics.json"):
            result["metrics_json"] = path
        elif name.endswith("_full_curve_analysis.txt"):
            result["analysis_txt"] = path
    return result


def rel_artifact_path(path, base_dir):
    if not path:
        return ""
    try:
        return os.path.relpath(path, base_dir).replace("\\", "/")
    except ValueError:
        return str(path).replace("\\", "/")


def write_test_horizon_summary(save_dir, epoch, rows):
    if not rows:
        return []

    summary_base = os.path.join(save_dir, f"epoch_{epoch:03d}_test_horizon_full_curve_summary")
    json_path = summary_base + ".json"
    csv_path = summary_base + ".csv"
    md_path = summary_base + ".md"

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)

    fieldnames = [
        "split",
        "requested_horizon_index",
        "effective_horizon_index",
        "horizon_step",
        "inverse_scale",
        "num_points",
        "mse",
        "mae",
        "rmse",
        "smape",
        "pearson",
        "peak_mae",
        "peak_rmse",
        "spectral_mae_db",
        "acf_mae",
        "skew_diff",
        "kurt_diff",
        "curve_png",
        "analysis_png",
        "metrics_json",
        "analysis_txt",
        "curve_csv",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        f"# Test Horizon Full-Curve Summary",
        "",
        f"Epoch: {epoch}",
        "",
        "All metrics are computed in normalized scale.",
        "",
        "| horizon_index | step | MSE | MAE | RMSE | Pearson | Peak MAE | Spectral MAE (dB) | Analysis | Curve |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for row in rows:
        lines.append(
            "| "
            f"{row['requested_horizon_index']} | "
            f"{row['horizon_step']} | "
            f"{row['mse']:.7f} | "
            f"{row['mae']:.7f} | "
            f"{row['rmse']:.7f} | "
            f"{row['pearson']:.7f} | "
            f"{row['peak_mae']:.7f} | "
            f"{row['spectral_mae_db']:.7f} | "
            f"[analysis]({rel_artifact_path(row['analysis_png'], save_dir)}) | "
            f"[curve]({rel_artifact_path(row['curve_png'], save_dir)}) |"
        )
    lines.extend(["", "## Analysis Figures", ""])
    for row in rows:
        analysis_rel = rel_artifact_path(row["analysis_png"], save_dir)
        curve_rel = rel_artifact_path(row["curve_png"], save_dir)
        lines.extend([
            f"### horizon_index={row['requested_horizon_index']} (step {row['horizon_step']})",
            "",
            f"![analysis hidx {row['requested_horizon_index']}]({analysis_rel})",
            "",
            f"![curve hidx {row['requested_horizon_index']}]({curve_rel})",
            "",
        ])
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    return [json_path, csv_path, md_path]


def build_test_horizon_summary_row(split_name, requested_horizon_index, metrics, paths, save_dir):
    path_map = full_curve_path_map(paths)
    effective_horizon_index = int(metrics.get("effective_horizon_index", metrics.get("horizon_index", requested_horizon_index)))
    row = {
        "split": split_name,
        "requested_horizon_index": int(requested_horizon_index),
        "effective_horizon_index": effective_horizon_index,
        "horizon_step": effective_horizon_index + 1,
        "inverse_scale": bool(metrics.get("inverse_scale", False)),
        "num_points": int(metrics.get("num_points", 0) or 0),
        "mse": float(metrics.get("mse", float("nan"))),
        "mae": float(metrics.get("mae", float("nan"))),
        "rmse": float(metrics.get("rmse", float("nan"))),
        "smape": float(metrics.get("smape", float("nan"))),
        "pearson": float(metrics.get("pearson", float("nan"))),
        "peak_mae": float(metrics.get("peak_mae", float("nan"))),
        "peak_rmse": float(metrics.get("peak_rmse", float("nan"))),
        "spectral_mae_db": float(metrics.get("spectral_mae_db", float("nan"))),
        "acf_mae": float(metrics.get("acf_mae", float("nan"))),
        "skew_diff": float(metrics.get("skew_diff", float("nan"))),
        "kurt_diff": float(metrics.get("kurt_diff", float("nan"))),
    }
    row.update(path_map)
    row.update({f"{key}_relative": rel_artifact_path(value, save_dir) for key, value in path_map.items()})
    return row


if __name__ == '__main__':
    raw_args = sys.argv[1:]
    args = parse_main_args(raw_args)
    if int(getattr(args, "full_curve_inverse", 0) or 0) != 0:
        args.full_curve_inverse = 0
    set_seed(args.seed)
    if not torch.cuda.is_available():
        raise RuntimeError("GPU is required for training. Please run on a CUDA-enabled environment.")
    accelerator = Accelerator(mixed_precision="no")

    for ii in range(args.itr):
        train_data, train_loader = data_provider(args, 'train')

        if args.data in {'RadarJournal', 'IPIX'} and hasattr(train_data, 'enc_in'):
            args.enc_in = train_data.enc_in
            args.c_out = getattr(train_data, 'output_dim', train_data.enc_in)
            args.dec_in = args.c_out
            args.target_idx = getattr(train_data, 'target_idx', args.target_idx)
            args.feature_cols = getattr(train_data, 'feature_cols', [])
            args.output_indices = getattr(train_data, 'output_indices', [])
            args.output_cols = getattr(train_data, 'output_cols', [])

        external_val_data, external_val_loader, external_val_args = build_eval_loader(args, "val", train_data)
        if external_val_loader is not None:
            vali_data, vali_loader = external_val_data, external_val_loader
        else:
            vali_data, vali_loader = data_provider(args, 'val')

        skip_test = bool(int(getattr(args, 'skip_test', 0)))
        test_data, test_loader, external_test_args = None, None, None

        assert_eval_compatible(train_data, vali_data, "validation data")

        setting = build_run_setting(args, ii)
        result_dir = experiment_result_dir(args, setting)
        path = checkpoint_output_dir(result_dir)
        args.content = load_content(args)
        model = build_model(args)

        if not os.path.exists(path) and accelerator.is_local_main_process:
            os.makedirs(path)
        if accelerator.is_local_main_process:
            os.makedirs(result_dir, exist_ok=True)

        log_file = None
        if args.save_log:
            log_file = log_output_file(result_dir)
        logger = TrainingLogger(accelerator, log_file)

        train_steps = len(train_loader)
        best_checkpoint = ValidationBestCheckpoint(accelerator=logger)
        early_stopping = ValidationEarlyStopping(
            patience=getattr(args, "early_stop_patience", 0),
            min_delta=getattr(args, "early_stop_min_delta", 0.0),
            warmup_epochs=getattr(args, "early_stop_warmup_epochs", 0),
        )

        trained_parameters = []
        for p in model.parameters():
            if p.requires_grad is True:
                trained_parameters.append(p)

        model_optim = optim.Adam(
            trained_parameters,
            lr=args.learning_rate,
            weight_decay=float(getattr(args, 'weight_decay', 0.00001)),
        )


        scheduler = None
        if args.lradj == 'COS':
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(model_optim, T_max=30, eta_min=5e-5)
        elif args.lradj == 'TST':
            scheduler = lr_scheduler.OneCycleLR(optimizer=model_optim,
                                                steps_per_epoch=train_steps,
                                                pct_start=args.pct_start,
                                                epochs=args.train_epochs,
                                                max_lr=args.learning_rate)

        train_criterion = nn.MSELoss()
        eval_criterion = nn.MSELoss()
        mae_metric = nn.L1Loss()

        total_params, trainable_params = count_parameters(model)
        logger.print(f"\n[Run {ii + 1}/{args.itr}] setting: {setting}")
        if log_file is not None:
            logger.print(f"[Log] saving training log to: {os.path.abspath(log_file)}")
        logger.print(f"[Artifacts] saving run results to: {os.path.abspath(result_dir)}")
        # SeaAnchorLLM support was removed with models/SeaAnchorLLM.py.
        # if args.model in {'TimeLLM', 'AutoTimes', 'S2IPLLM', 'S2IP-LLM', 'S2IP_LLM', 'TimeCMA', 'SeaAnchorLLM'}:
        if args.model in {'TimeLLM', 'AutoTimes', 'S2IPLLM', 'S2IP-LLM', 'S2IP_LLM', 'TimeCMA'}:
            logger.print(
                f"[LLM] llm_model={args.llm_model} | "
                f"llm_model_path={getattr(args, 'llm_model_path', '') or '<built-in default>'} | "
                f"llm_layers={args.llm_layers} | llm_dim={args.llm_dim}"
            )
        logger.print(
            f"[Data] train/val samples: {safe_len(train_data)}/{safe_len(vali_data)} | "
            f"iters per epoch: {train_steps}/{safe_loader_len(vali_loader)}"
        )
        if external_val_args is not None:
            logger.print(
                f"[External Validation] data={external_val_args.data} | "
                f"root_path={external_val_args.root_path} | data_path={external_val_args.data_path} | "
                f"split_mode={getattr(external_val_args, 'radar_journal_split_mode', getattr(external_val_args, 'ipix_split_mode', ''))} | "
                f"shared_train_scaler={int(bool(getattr(external_val_args, 'shared_scaler_state', None)))}"
            )
        if skip_test:
            logger.print("[Test] disabled by skip_test=1.")
        elif str(getattr(args, 'external_test_data', '') or '').strip():
            logger.print(
                f"[External Test] configured for post-training evaluation: "
                f"data={getattr(args, 'external_test_data', '')} | "
                f"root_path={getattr(args, 'external_test_root_path', '') or args.root_path} | "
                f"data_path={getattr(args, 'external_test_data_path', '') or args.data_path} | "
                f"split_mode={getattr(args, 'external_test_split_mode', 'all')}"
            )
        else:
            logger.print("[Test] standard test split will be loaded after validation-best checkpoint selection.")
        if args.data == 'RadarJournal':
            feature_cols = getattr(train_data, 'feature_cols', [])
            logger.print(
                f"[RadarJournal Data] target={getattr(train_data, 'target', args.target)} | "
                f"target_idx={getattr(train_data, 'target_idx', args.target_idx)} | "
                f"enc_in={getattr(train_data, 'enc_in', args.enc_in)} | "
                f"c_out={getattr(train_data, 'output_dim', args.c_out)} | "
                f"scale={args.scale} | "
                f"feature_set={getattr(args, 'radar_journal_feature_set', '')} | "
                f"sequence_mode={getattr(args, 'radar_journal_sequence_mode', '')} | "
                f"split_mode={getattr(args, 'radar_journal_split_mode', 'time')} | "
                f"split={getattr(args, 'radar_journal_train_ratio', 0.7):.2f}/"
                f"{getattr(args, 'radar_journal_val_ratio', 0.15):.2f}/"
                f"{1.0 - getattr(args, 'radar_journal_train_ratio', 0.7) - getattr(args, 'radar_journal_val_ratio', 0.15):.2f} | "
                f"split_context={getattr(args, 'radar_journal_split_context', '')} | "
                f"clutter_only={int(getattr(args, 'clutter_only', 0))} | "
                f"scaler_type={getattr(args, 'scaler_type', 'standard')} | "
                f"train_stride={getattr(args, 'train_stride', '')} | "
                f"predict_stride={getattr(args, 'predict_stride', '')} | "
                f"roll_window={getattr(args, 'radar_journal_roll_window', '')} | "
                f"lags={getattr(args, 'radar_journal_lag_list', '')}"
            )
            logger.print(
                f"[RadarJournal Data] target_mean={getattr(train_data, 'target_mean', 0.0):.6f} | "
                f"target_std={getattr(train_data, 'target_std', 1.0):.6f} | "
                f"features={feature_cols} | outputs={getattr(train_data, 'output_cols', [])}"
            )
        elif args.data == 'IPIX':
            feature_cols = getattr(train_data, 'feature_cols', [])
            logger.print(
                f"[IPIX Data] target={getattr(train_data, 'target', args.target)} | "
                f"target_idx={getattr(train_data, 'target_idx', args.target_idx)} | "
                f"enc_in={getattr(train_data, 'enc_in', args.enc_in)} | "
                f"c_out={getattr(train_data, 'output_dim', args.c_out)} | "
                f"scale={args.scale} | "
                f"feature_set={getattr(args, 'ipix_feature_set', '')} | sequence_mode={getattr(args, 'ipix_sequence_mode', '')} | "
                f"split_mode={getattr(args, 'ipix_split_mode', 'time')} | "
                f"split={getattr(args, 'ipix_train_ratio', 0.7):.2f}/{getattr(args, 'ipix_val_ratio', 0.15):.2f}/"
                f"{1.0 - getattr(args, 'ipix_train_ratio', 0.7) - getattr(args, 'ipix_val_ratio', 0.15):.2f} | "
                f"split_context={getattr(args, 'ipix_split_context', '')} | "
                f"roll_window={getattr(args, 'ipix_roll_window', '')} | lags={getattr(args, 'ipix_lag_list', '')}"
            )
            logger.print(
                f"[IPIX Data] target_mean={getattr(train_data, 'target_mean', 0.0):.6f} | "
                f"target_std={getattr(train_data, 'target_std', 1.0):.6f} | "
                f"features={feature_cols} | outputs={getattr(train_data, 'output_cols', [])}"
            )
        logger.print(
            f"[Model] total params: {total_params:,} | trainable params: {trainable_params:,} | "
            f"trainable ratio: {100.0 * trainable_params / max(total_params, 1):.4f}%"
        )

        # if str(args.model).startswith('SeaTwinLLM'):
        #     routing_debug_info = getattr(model, 'routing_debug_info', None)
        #     if routing_debug_info:
        #         logger.print(f"[SeaTwinLLM Routing] {json.dumps(routing_debug_info, ensure_ascii=False)}")

        logger.print(
            f"[Config] bs={args.batch_size}, eval_bs={args.eval_batch_size}, seq/label/pred={args.seq_len}/{args.label_len}/{args.pred_len}, "
            f"lr={args.learning_rate:.10f}, weight_decay={float(getattr(args, 'weight_decay', 0.005)):.6g}, "
            f"precision=fp32, lradj={args.lradj}, "
            f"log_interval={args.log_interval}"
        )
        logger.print(
            f"[Early Stopping] enabled={int(early_stopping.enabled)} "
            f"monitor=val_mse patience={early_stopping.patience} "
            f"min_delta={early_stopping.min_delta:.10g} warmup_epochs={early_stopping.warmup_epochs}"
        )
        logger.print(
            f"[Forecast] horizon={args.pred_len}, use_prediction_as_input={int(args.use_prediction_as_input)}, "
            f"predict_stride={args.predict_stride}"
        )
        if int(args.use_prediction_as_input):
            logger.print(
                "[Forecast] validation/final-test feeds each first-step prediction back into the input window "
                "until pred_len steps are generated."
            )
        else:
            logger.print(
                "[Forecast] validation/final-test predicts the full pred_len horizon from observed history "
                "without feeding predictions back into the input window."
            )
        # if uses_seatwin_segmented_loss(args.model):
        #     logger.print(
        #         "[Loss] fixed segmented loss enabled: "
        #         "overall_mse + 0.5*mse@1-30 + 0.3*mse@31-100 + 0.2*mse@101-192"
        #     )
        artifact_dir = result_dir if args.save_full_curve_fig else None
        if args.save_full_curve_fig:
            logger.print(
                f"[Full Curve] saving normalized periodic validation full-sequence curves to: {os.path.abspath(result_dir)} | "
                f"interval={max(int(getattr(args, 'full_curve_interval', 0)), 1)}"
            )

        if scheduler is not None:
            train_loader, vali_loader, model, model_optim, scheduler = accelerator.prepare(
                train_loader, vali_loader, model, model_optim, scheduler)
        else:
            train_loader, vali_loader, model, model_optim = accelerator.prepare(
                train_loader, vali_loader, model, model_optim)

        global_start_time = time.time()
        total_expected_iters = args.train_epochs * max(train_steps, 1)
        start_epoch = 0
        global_step = 0
        start_epoch, global_step = load_training_state(
            args,
            logger,
            model,
            model_optim,
            scheduler,
            best_checkpoint,
            early_stopping,
            path,
            setting,
            train_steps,
            logger,
        )
        global_step = min(max(int(global_step), 0), total_expected_iters)
        if start_epoch >= args.train_epochs:
            logger.print(
                f"[Resume] completed_epochs={start_epoch}/{args.train_epochs}; "
                "skipping training loop and running final evaluation."
            )
        best_val_mse = float(getattr(best_checkpoint, "best_val_mse", np.inf))

        for epoch in range(start_epoch, args.train_epochs):
            train_loss = []
            train_main_loss = []
            train_segment_loss = {"short": [], "mid": [], "long": []}
            epoch_train_start = time.time()
            log_window_start = time.time()
            log_window_loss = 0.0
            log_window_main_loss = 0.0
            log_window_segment_loss = {"short": 0.0, "mid": 0.0, "long": 0.0}
            log_window_steps = 0
            interval = max(int(args.log_interval), 1)

            model.train()
            logger.print(
                f"\n[Epoch {epoch + 1}/{args.train_epochs}] total_iters={train_steps} "
                f"(global {global_step}/{total_expected_iters})"
            )
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in tqdm(enumerate(train_loader)):
                model_optim.zero_grad()

                batch_x = batch_x.float().to(accelerator.device)
                batch_y = batch_y.float().to(accelerator.device)
                batch_x_mark = batch_x_mark.float().to(accelerator.device)
                batch_y_mark = batch_y_mark.float().to(accelerator.device)

                outputs = forward_forecast_once(args, model, batch_x, batch_x_mark, batch_y, batch_y_mark)
                target_y = select_future_target(args, batch_y, get_forecast_horizon(args)).to(accelerator.device)
                loss, main_loss, segment_losses = compute_training_loss(
                    args,
                    outputs,
                    target_y,
                    train_criterion,
                    model=model,
                )

                loss_value = loss.item()
                main_loss_value = main_loss.item()
                segment_loss_values = {
                    key: float(value.item())
                    for key, value in segment_losses.items()
                }
                train_loss.append(loss_value)
                train_main_loss.append(main_loss_value)
                for key, value in segment_loss_values.items():
                    train_segment_loss[key].append(value)
                    log_window_segment_loss[key] += value
                log_window_loss += loss_value
                log_window_main_loss += main_loss_value
                log_window_steps += 1
                global_step += 1

                accelerator.backward(loss)
                gradient_clip = float(getattr(args, "gradient_clip", 0.0) or 0.0)
                if gradient_clip > 0:
                    accelerator.clip_grad_norm_(model.parameters(), gradient_clip)
                model_optim.step()

                if args.lradj == 'TST' and scheduler is not None:
                    adjust_learning_rate(accelerator, model_optim, scheduler, epoch + 1, args, printout=False)
                    scheduler.step()

                if ((i + 1) % interval == 0) or ((i + 1) == train_steps):
                    now = time.time()
                    window_elapsed = max(now - log_window_start, 1e-8)
                    sec_per_iter = window_elapsed / max(log_window_steps, 1)
                    it_per_sec = max(log_window_steps, 1) / window_elapsed
                    epoch_eta = sec_per_iter * max(train_steps - (i + 1), 0)

                    total_elapsed = now - global_start_time
                    total_eta = (total_elapsed / max(global_step, 1)) * max(total_expected_iters - global_step, 0)
                    avg_window_loss = log_window_loss / max(log_window_steps, 1)
                    avg_window_main_loss = log_window_main_loss / max(log_window_steps, 1)
                    segment_msg = ""
                    if segment_loss_values:
                        segment_msg = (
                            f" seg_short={log_window_segment_loss['short'] / max(log_window_steps, 1):.7f}"
                            f" seg_mid={log_window_segment_loss['mid'] / max(log_window_steps, 1):.7f}"
                            f" seg_long={log_window_segment_loss['long'] / max(log_window_steps, 1):.7f}"
                        )
                    lr_now = model_optim.param_groups[0]['lr']

                    mem_msg = ""
                    if torch.cuda.is_available():
                        mem_alloc = torch.cuda.memory_allocated() / (1024 ** 2)
                        mem_reserved = torch.cuda.memory_reserved() / (1024 ** 2)
                        mem_msg = f" | mem(MB) alloc/resv={mem_alloc:.1f}/{mem_reserved:.1f}"

                    logger.print(
                        f"[Train] epoch={epoch + 1}/{args.train_epochs} iter={i + 1}/{train_steps} "
                        f"global={global_step}/{total_expected_iters} "
                        f"loss={loss_value:.7f} main={main_loss_value:.7f} "
                        f"avg_loss={avg_window_loss:.7f} avg_main={avg_window_main_loss:.7f} "
                        f"{segment_msg} "
                        f"lr={lr_now:.10f} "
                        f"speed={it_per_sec:.2f}it/s ({sec_per_iter:.4f}s/it) "
                        f"eta_epoch={format_seconds(epoch_eta)} eta_total={format_seconds(total_eta)}"
                        f"{mem_msg}"
                    )

                    log_window_start = now
                    log_window_loss = 0.0
                    log_window_main_loss = 0.0
                    log_window_segment_loss = {"short": 0.0, "mid": 0.0, "long": 0.0}
                    log_window_steps = 0

            epoch_cost = time.time() - epoch_train_start
            train_loss = np.average(train_loss) if len(train_loss) > 0 else 0.0
            train_main_loss = np.average(train_main_loss) if len(train_main_loss) > 0 else 0.0
            train_segment_avg = {
                key: np.average(values) if len(values) > 0 else 0.0
                for key, values in train_segment_loss.items()
            }
            # if is_new_seatwin_experiment(args.model):
            #     vali_mse, vali_mae, vali_rmse, vali_segments = vali(
            #         args, accelerator, model, vali_data, vali_loader,
            #         eval_criterion, mae_metric, return_segments=True
            #     )
            # else:
            vali_mse, vali_mae, vali_rmse = vali(
                args, accelerator, model, vali_data, vali_loader,
                eval_criterion, mae_metric
            )
            vali_segments = {}
            if np.isfinite(vali_mse):
                checkpoint_improved = best_checkpoint(vali_mse, model, path, epoch + 1)
            else:
                checkpoint_improved = False
                logger.print(
                    f"[Validation][Warning] non-finite val_mse={vali_mse} at epoch={epoch + 1}; "
                    "the validation-best checkpoint was not updated."
                )
            early_stop_improved, should_early_stop = early_stopping.update(vali_mse, epoch + 1)
            best_val_mse = min(best_val_mse, vali_mse)
            train_segment_msg = ""

            # if uses_seatwin_segmented_loss(args.model):
            #     train_segment_msg = (
            #         f"train_short_mse={train_segment_avg['short']:.7f} "
            #         f"train_mid_mse={train_segment_avg['mid']:.7f} "
            #         f"train_long_mse={train_segment_avg['long']:.7f} "
            #     )

            val_segment_msg = format_segment_metrics(vali_segments)
            if val_segment_msg:
                val_segment_msg = val_segment_msg + " "

            logger.print(
                f"[Epoch Summary] epoch={epoch + 1}/{args.train_epochs} total_iters={train_steps} "
                f"epoch_time={epoch_cost:.2f}s train_mse={train_loss:.7f} "
                f"train_main_mse={train_main_loss:.7f} "
                f"{train_segment_msg}"
                f"val_mse={vali_mse:.7f} val_mae={vali_mae:.7f} val_rmse={vali_rmse:.7f} "
                f"{val_segment_msg}"
                f"lr={model_optim.param_groups[0]['lr']:.10f} best_val_mse={best_val_mse:.7f}"
            )
            logger.print(
                f"[Best Checkpoint] improved={int(checkpoint_improved)} "
                f"best_epoch={best_checkpoint.best_epoch} best_val_mse={best_checkpoint.best_val_mse:.7f} "
                f"checkpoint={os.path.abspath(os.path.join(path, 'checkpoint'))}"
            )
            logger.print(
                f"[Early Stopping] improved={int(early_stop_improved)} "
                f"bad_epochs={early_stopping.bad_epochs}/{early_stopping.patience} "
                f"best_val_mse={early_stopping.best_val_mse:.7f}"
            )

            full_curve_interval = max(int(getattr(args, 'full_curve_interval', 0)), 0)
            should_save_full_curve = (
                args.save_full_curve_fig
                and artifact_dir is not None
                and full_curve_interval > 0
                and ((epoch + 1) % full_curve_interval == 0)
            )
            if should_save_full_curve:
                try:
                    val_paths, val_curve_metrics = visualize_full_test_curve(
                        args, accelerator, model, vali_loader, 'val', epoch + 1, artifact_dir,
                        horizon_index=0,
                        max_points=args.full_curve_max_points,
                        inverse=False
                    )
                    logger.print(
                        f"[Full Curve] epoch={epoch + 1} val_files={len(val_paths)} | "
                        f"val_mse={val_curve_metrics.get('mse', float('nan')):.7f} "
                        f"val_mae={val_curve_metrics.get('mae', float('nan')):.7f} "
                        f"val_rmse={val_curve_metrics.get('rmse', float('nan')):.7f} "
                        f"val_pearson={val_curve_metrics.get('pearson', float('nan')):.7f} "
                        f"val_peak_mae={val_curve_metrics.get('peak_mae', float('nan')):.7f} "
                        f"val_spectral_mae_db={val_curve_metrics.get('spectral_mae_db', float('nan')):.7f} | "
                        f"dir={os.path.abspath(artifact_dir)}"
                    )
                except Exception as exc:
                    logger.print(f"[Full Curve][Error] failed to save periodic normalized validation full-sequence curves: {repr(exc)}")
                    raise

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            if args.lradj != 'TST':
                if args.lradj == 'COS' and scheduler is not None:
                    scheduler.step()
                    logger.print("lr = {:.10f}".format(model_optim.param_groups[0]['lr']))
                else:
                    if epoch == 0:
                        args.learning_rate = model_optim.param_groups[0]['lr']
                        logger.print("lr = {:.10f}".format(model_optim.param_groups[0]['lr']))
                    adjust_learning_rate(logger, model_optim, scheduler, epoch + 1, args, printout=True)

            else:
                if scheduler is not None:
                    logger.print('Updating learning rate to {}'.format(scheduler.get_last_lr()[0]))

            save_training_state(
                args,
                logger,
                model,
                model_optim,
                scheduler,
                best_checkpoint,
                path,
                epoch + 1,
                global_step,
                train_steps,
                setting,
                early_stopping=early_stopping,
            )
            logger.print(
                f"[Resume] saved training state: completed_epochs={epoch + 1}/{args.train_epochs} "
                f"state={os.path.abspath(training_state_file(path))}"
            )
            if should_early_stop:
                logger.print(
                    f"[Early Stopping] triggered at epoch={epoch + 1}; "
                    f"validation MSE did not improve by at least {early_stopping.min_delta:.10g} "
                    f"for {early_stopping.bad_epochs} monitored epochs."
                )
                break

        accelerator.wait_for_everyone()
        best_checkpoint_path = os.path.join(path, 'checkpoint')

        if os.path.exists(best_checkpoint_path):
            unwrapped_model = accelerator.unwrap_model(model)
            state_dict = torch.load(best_checkpoint_path, map_location=accelerator.device)
            unwrapped_model.load_state_dict(state_dict)
            logger.print(
                f"[Best Checkpoint] restored validation-best model from: {os.path.abspath(best_checkpoint_path)} "
                f"| best_epoch={best_checkpoint.best_epoch} best_val_mse={best_checkpoint.best_val_mse:.7f}"
            )
        else:
            logger.print(f"[Best Checkpoint] not found, using the last epoch model: {os.path.abspath(best_checkpoint_path)}")

        if skip_test:
            logger.print("[Test] disabled by skip_test=1; skipping final test evaluation.")
        else:
            logger.print("[Test] loading test split for final evaluation after validation-best checkpoint selection.")
            test_data, test_loader, external_test_args = build_test_loader(args, train_data)
            assert_eval_compatible(train_data, test_data, "test data")
            logger.print(
                f"[Test] final test samples: {safe_len(test_data)} | "
                f"iters: {safe_loader_len(test_loader)}"
            )
            if external_test_args is not None:
                logger.print(
                    f"[External Test] data={external_test_args.data} | "
                    f"root_path={external_test_args.root_path} | data_path={external_test_args.data_path} | "
                    f"split_mode={getattr(external_test_args, 'radar_journal_split_mode', getattr(external_test_args, 'ipix_split_mode', ''))} | "
                    f"shared_train_scaler={int(bool(getattr(external_test_args, 'shared_scaler_state', None)))}"
                )
            test_loader = accelerator.prepare(test_loader)

        def evaluate_best_model(inverse=False):
            # if is_new_seatwin_experiment(args.model):
            #     val_mse, val_mae, val_rmse, val_segments = vali(
            #         args, accelerator, model, vali_data, vali_loader,
            #         eval_criterion, mae_metric, return_segments=True, inverse=inverse
            #     )
            #     if test_loader is not None:
            #         test_mse, test_mae, test_rmse, test_segments = vali(
            #             args, accelerator, model, test_data, test_loader,
            #             eval_criterion, mae_metric, return_segments=True, inverse=inverse
            #         )
            #     else:
            #         test_mse, test_mae, test_rmse, test_segments = float('nan'), float('nan'), float('nan'), {}
            # else:
            val_mse, val_mae, val_rmse = vali(
                args, accelerator, model, vali_data, vali_loader,
                eval_criterion, mae_metric, inverse=inverse
            )
            if test_loader is not None:
                test_mse, test_mae, test_rmse = vali(
                    args, accelerator, model, test_data, test_loader,
                    eval_criterion, mae_metric, inverse=inverse
                )
            else:
                test_mse, test_mae, test_rmse = float('nan'), float('nan'), float('nan')
            val_segments = {}
            test_segments = {}
            return val_mse, val_mae, val_rmse, val_segments, test_mse, test_mae, test_rmse, test_segments

        (
            final_val_mse,
            final_val_mae,
            final_val_rmse,
            final_val_segments,
            final_test_mse,
            final_test_mae,
            final_test_rmse,
            final_test_segments,
        ) = evaluate_best_model(inverse=False)

        def print_best_model_evaluation(label, val_mse, val_mae, val_rmse, val_segments,
                                        test_mse, test_mae, test_rmse, test_segments):
            final_val_segment_msg = format_segment_metrics(val_segments)
            final_test_segment_msg = format_segment_metrics(test_segments)
            if final_val_segment_msg:
                final_val_segment_msg = " " + final_val_segment_msg
            if final_test_segment_msg:
                final_test_segment_msg = " " + final_test_segment_msg
            logger.print(
                f"{label} val_mse={val_mse:.7f} val_mae={val_mae:.7f} val_rmse={val_rmse:.7f}"
                f"{final_val_segment_msg} "
                + (
                    f"test_mse={test_mse:.7f} test_mae={test_mae:.7f} test_rmse={test_rmse:.7f}"
                    f"{final_test_segment_msg}"
                    if test_loader is not None
                    else "test=disabled"
                )
            )

        print_best_model_evaluation(
            "[Best Model Evaluation]",
            final_val_mse,
            final_val_mae,
            final_val_rmse,
            final_val_segments,
            final_test_mse,
            final_test_mae,
            final_test_rmse,
            final_test_segments,
        )

        if args.save_full_curve_fig and artifact_dir is not None:
            best_curve_epoch = best_checkpoint.best_epoch if best_checkpoint.best_epoch > 0 else args.train_epochs
            try:
                val_paths, val_curve_metrics = visualize_full_test_curve(
                    args, accelerator, model, vali_loader, 'val_hidx000', best_curve_epoch, artifact_dir,
                    horizon_index=0,
                    max_points=args.full_curve_max_points,
                    inverse=False
                )
                test_summary_rows = []
                test_total_files = 0
                if test_loader is not None:
                    requested_test_horizons = parse_horizon_indices(
                        getattr(args, "full_curve_test_horizon_indices", "0,31,63,127,255,511")
                    )
                    max_horizon_index = max(0, int(args.pred_len) - 1)
                    valid_test_horizons = []
                    skipped_test_horizons = []
                    for horizon_index in requested_test_horizons:
                        if horizon_index <= max_horizon_index:
                            valid_test_horizons.append(horizon_index)
                        else:
                            skipped_test_horizons.append(horizon_index)
                    if skipped_test_horizons:
                        logger.print(
                            f"[Best Model Full Curve][Warning] skipped test horizon_index values beyond "
                            f"pred_len={args.pred_len}: {skipped_test_horizons}"
                        )
                    for horizon_index in valid_test_horizons:
                        split_name = f"test_hidx{horizon_index:03d}"
                        test_paths, test_curve_metrics = visualize_full_test_curve(
                            args, accelerator, model, test_loader, split_name, best_curve_epoch, artifact_dir,
                            horizon_index=horizon_index,
                            max_points=args.full_curve_max_points,
                            inverse=False
                        )
                        test_total_files += len(test_paths)
                        test_summary_rows.append(
                            build_test_horizon_summary_row(
                                split_name,
                                horizon_index,
                                test_curve_metrics,
                                test_paths,
                                artifact_dir,
                            )
                        )
                        logger.print(
                            f"[Best Model Full Curve][Test Horizon] "
                            f"hidx={horizon_index} files={len(test_paths)} "
                            f"mse={test_curve_metrics.get('mse', float('nan')):.7f} "
                            f"mae={test_curve_metrics.get('mae', float('nan')):.7f} "
                            f"rmse={test_curve_metrics.get('rmse', float('nan')):.7f} "
                            f"pearson={test_curve_metrics.get('pearson', float('nan')):.7f} "
                            f"peak_mae={test_curve_metrics.get('peak_mae', float('nan')):.7f} "
                            f"spectral_mae_db={test_curve_metrics.get('spectral_mae_db', float('nan')):.7f}"
                        )
                    summary_paths = write_test_horizon_summary(artifact_dir, best_curve_epoch, test_summary_rows)
                else:
                    summary_paths = []
                    test_summary_rows = []
                logger.print(
                    f"[Best Model Full Curve] epoch={best_curve_epoch} "
                    f"val_files={len(val_paths)} test_horizon_files={test_total_files} "
                    f"test_horizons={len(test_summary_rows)} summary_files={len(summary_paths)} | "
                    f"val_mse={val_curve_metrics.get('mse', float('nan')):.7f} "
                    f"val_mae={val_curve_metrics.get('mae', float('nan')):.7f} "
                    f"val_rmse={val_curve_metrics.get('rmse', float('nan')):.7f} "
                    f"val_pearson={val_curve_metrics.get('pearson', float('nan')):.7f} "
                    f"val_peak_mae={val_curve_metrics.get('peak_mae', float('nan')):.7f} "
                    f"val_spectral_mae_db={val_curve_metrics.get('spectral_mae_db', float('nan')):.7f} | "
                    + (
                        f"summary={os.path.abspath(summary_paths[1]) if len(summary_paths) > 1 else '<not-written>'} | "
                        if test_loader is not None
                        else "test=disabled | "
                    )
                    + f"dir={os.path.abspath(artifact_dir)}"
                )
            except Exception as exc:
                logger.print(f"[Best Model Full Curve][Error] failed to save final normalized full-sequence curves: {repr(exc)}")
                raise

        # Keep final validation/test reporting in normalized scale only.
        # Inverse-scale evaluation is intentionally disabled for this experiment protocol.

        logger.print(
            f"[Run Done] {setting} | used_time={format_seconds(time.time() - global_start_time)} "
            f"| total_iters={global_step}"
        )
        mark_training_state_final_evaluation_done(
            args,
            logger,
            best_checkpoint,
            path,
            setting,
            train_steps,
            global_step,
        )

    accelerator.wait_for_everyone()

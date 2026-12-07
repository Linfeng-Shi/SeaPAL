import json
import os
import re
import subprocess
import sys
import hashlib
from datetime import datetime
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PYTHON_EXE = Path(r"D:\shilinfeng\miniconda3\envs\torch22\python.exe")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.config_args import parse_main_args
from configs._base import RADAR_JOURNAL_COMMON_RANGE_BINS


DEEP_RUNS = [
    {
        "model": "AR",
        "name": "ar",
        "extra_args": [
            "--ar_factor_dims", "608,288,256,160,96",
            "--batch_size", "64",
            "--eval_batch_size", "64",
            "--weight_decay", "0.0",
        ],
    },
    {
        "model": "DLinear",
        "name": "dlinear",
        "extra_args": [
            "--dlinear_factor_dims", "640,160,128,96,64",
            "--batch_size", "64",
            "--eval_batch_size", "64",
            "--weight_decay", "0.0",
        ],
    },
    {
        "model": "LSTM",
        "name": "lstm",
        "extra_args": [
            "--d_model", "160",
            "--e_layers", "2",
            "--lstm_head_dim", "96",
            "--weight_decay", "0.0",
            "--batch_size", "64",
            "--eval_batch_size", "64",
        ],
    },
    {"model": "Autoformer", "name": "autoformer"},
    {"model": "iTransformer", "name": "itransformer"},
    {"model": "TimeMixer", "name": "timemixer"},
    {"model": "TimeXer", "name": "timexer"},
]


LLM_RUNS = [
    # {
    #     "model": "AutoTimes",
    #     "name": "autotimes",
    #     "extra_args": [
    #         "--llm_model", "GPT2",
    #         "--llm_model_path", "./hf/gpt2",
    #         "--llm_layers", "12",
    #         "--d_model", "768",
    #         "--d_ff", "768",
    #         "--autotimes_token_len", "32",
    #         "--autotimes_mlp_hidden_dim", "512",
    #         "--autotimes_mlp_hidden_layers", "2",
    #         "--autotimes_mlp_activation", "tanh",
    #         "--autotimes_mix_embeds", "0",
    #         "--batch_size", "128",
    #         "--eval_batch_size", "128",
    #     ],
    # },
    {
        "model": "S2IPLLM",
        "name": "s2ipllm",
        "extra_args": [
            "--llm_model", "GPT2",
            "--llm_model_path", "./hf/gpt2",
            "--llm_layers", "12",
            "--d_model", "768",
            "--d_ff", "768",
            "--patch_len", "8",
            "--stride", "8",
            "--s2ip_d_model", "768",
            "--s2ip_patch_size", "8 ",
            "--s2ip_stride", "8",
            "--s2ip_prompt_count", "1000",
            "--s2ip_prompt_tokens", "4",
            "--s2ip_prompt_init", "uniform",
            "--s2ip_gpt_layers", "12",
            "--s2ip_sim_coef", "-0.05",
            "--s2ip_trend_length", "24",
            "--s2ip_seasonal_length", "24",
            "--batch_size", "512",
            "--eval_batch_size", "512",
        ],
    },
    # {
    #     "model": "TimeCMA",
    #     "name": "timecma",
    #     "extra_args": [
    #         "--llm_model", "GPT2",
    #         "--llm_model_path", "./hf/gpt2",
    #         "--llm_layers", "12",
    #         "--d_model", "64",
    #         "--d_ff", "64",
    #         "--n_heads", "8",
    #         "--e_layers", "1",
    #         "--d_layers", "2",
    #         "--timecma_channel", "64",
    #         "--timecma_d_ff", "64",
    #         "--timecma_heads", "8",
    #         "--timecma_e_layers", "1",
    #         "--timecma_d_layers", "2",
    #         "--timecma_dropout", "0.1",
    #         "--timecma_llm_layers", "12",
    #         "--timecma_prompt_max_length", "256",
    #         "--timecma_prompt_precision", "5",
    #         "--timecma_domain_description", "RadarJournal sea-clutter amplitude sequence.",
    #         "--learning_rate", "0.0001",
    #         "--batch_size", "512",
    #         "--eval_batch_size", "512",
    #     ],
    # },
]


DEEP_TRAIN_ARGS = [
    "--lradj", "COS",
    "--learning_rate", "0.001",
    "--weight_decay", "0.000001",
    "--train_epochs", "100",
    "--batch_size", "384",
    "--eval_batch_size", "384",
    "--full_curve_interval", "30",
]


LLM_TRAIN_ARGS = [
    "--lradj", "COS",
    "--learning_rate", "0.001",
    "--weight_decay", "0.000001",
    "--train_epochs", "100",
    "--full_curve_interval", "20",
]


def safe_path_name(text):
    text = str(text)
    for ch in ['\\', '/', ':', '*', '?', '"', '<', '>', '|', ' ', '\t', '\n']:
        text = text.replace(ch, '_')
    return text


def compact_path_name(text, max_len=96):
    safe = safe_path_name(text)
    if len(safe) <= max_len:
        return safe
    digest = hashlib.sha1(safe.encode("utf-8")).hexdigest()[:10]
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


def build_run_setting(args, run_idx):
    task_token = safe_path_name(getattr(args, "radar_task_name", "") or "none")
    prompt_hash = hashlib.sha1(str(getattr(args, "radar_task_prompt", "") or "").encode("utf-8")).hexdigest()[:8]
    return (
        f"{args.task_name}_{args.model_id}_{args.model}_{args.data}_ft{args.features}_"
        f"sl{args.seq_len}_ll{args.label_len}_pl{args.pred_len}_"
        f"upi{int(args.use_prediction_as_input)}_ps{args.predict_stride}_"
        f"ei{args.enc_in}_di{args.dec_in}_co{args.c_out}_"
        f"dm{args.d_model}_nh{args.n_heads}_el{args.e_layers}_dl{args.d_layers}_"
        f"df{args.d_ff}_fc{args.factor}_eb{args.embed}_rt{task_token}_ph{prompt_hash}_{run_idx}"
    )


def experiment_output_name(args, setting, max_len=96):
    parts = [
        safe_path_name(getattr(args, "data", "") or "data").strip("_"),
        safe_path_name(getattr(args, "model", "") or "model").strip("_"),
    ]
    comment = dedupe_model_comment(
        getattr(args, "model_comment", ""),
        getattr(args, "model", ""),
        getattr(args, "model_id", ""),
    )
    if comment:
        parts.append(compact_path_name(comment, max_len=32))

    parts.extend([
        f"sl{args.seq_len}",
        f"ll{args.label_len}",
        f"pl{args.pred_len}",
        f"pi{int(args.use_prediction_as_input)}",
        f"ps{args.predict_stride}",
        hashlib.sha1(setting.encode("utf-8")).hexdigest()[:8],
    ])
    name = "_".join(part for part in parts if part)
    return compact_path_name(name, max_len=max_len)


def result_dir_for_run(args, run_idx):
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = PROJECT_ROOT / output_dir
    setting = build_run_setting(args, run_idx)
    return output_dir / experiment_output_name(args, setting, max_len=96)


EPOCH_SUMMARY_RE = re.compile(r"\[Epoch Summary\]\s+epoch=(\d+)/(\d+)")


def has_run_done_log(result_dir):
    logs = sorted(result_dir.glob("train_*.log"))
    if not logs:
        return False
    for log_path in logs:
        try:
            if "[Run Done]" in log_path.read_text(encoding="utf-8", errors="ignore"):
                return True
        except OSError:
            continue
    return False


def load_training_state_metadata(result_dir):
    metadata_path = result_dir / "checkpoints" / "training_state.json"
    if not metadata_path.exists():
        return None
    try:
        return json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def max_completed_epoch_from_logs(result_dir):
    max_epoch = 0
    logs = sorted(result_dir.glob("train_*.log"))
    for log_path in logs:
        try:
            for line in log_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                match = EPOCH_SUMMARY_RE.search(line)
                if match:
                    max_epoch = max(max_epoch, int(match.group(1)))
        except OSError:
            continue
    return max_epoch


def has_test_horizon_summary(result_dir):
    return any(result_dir.glob("epoch_*_test_horizon_full_curve_summary.csv"))


def is_result_complete(result_dir, expected_epochs, require_test_horizon_summary=False):
    checkpoint_path = result_dir / "checkpoints" / "checkpoint"
    if not checkpoint_path.exists():
        return False
    if require_test_horizon_summary and not has_test_horizon_summary(result_dir):
        return False

    metadata = load_training_state_metadata(result_dir)
    if metadata is not None:
        return (
            int(metadata.get("completed_epochs", 0) or 0) >= int(expected_epochs)
            and bool(metadata.get("final_evaluation_done", False))
        )

    return has_run_done_log(result_dir) and max_completed_epoch_from_logs(result_dir) >= int(expected_epochs)


def run_cli_args(common_args, family_args, spec):
    return [
        *common_args,
        *family_args,
        "--model",
        spec["model"],
        "--model_comment",
        spec["name"],
        *spec.get("extra_args", []),
    ]


def completed_result_dirs(common_args, family_args, spec):
    args = parse_main_args(run_cli_args(common_args, family_args, spec))
    run_count = int(getattr(args, "itr", 1))
    result_dirs = [result_dir_for_run(args, run_idx) for run_idx in range(run_count)]
    require_test_horizon_summary = (
        bool(int(getattr(args, "save_full_curve_fig", 0)))
        and not bool(int(getattr(args, "skip_test", 0)))
        and bool(str(getattr(args, "full_curve_test_horizon_indices", "") or "").strip())
    )
    completed = [
        result_dir
        for result_dir in result_dirs
        if is_result_complete(result_dir, args.train_epochs, require_test_horizon_summary=require_test_horizon_summary)
    ]
    return result_dirs, completed


def write_group_config(output_dir, payload):
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "experiment_config.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    lines = [
        f"# {payload['group_name']}",
        "",
        f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        payload.get("note", ""),
        "",
        "## Protocol",
        "",
        payload.get("protocol", ""),
        "",
        "## Shared Arguments",
        "",
        "```text",
        *payload.get("common_args", []),
        "```",
        "",
        "## Runs",
        "",
    ]
    for spec in payload.get("runs", []):
        lines.append(f"- {spec['family']} | {spec['model']} | {spec['name']}")
    (output_dir / "experiment_config.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_spec(common_args, family_args, spec):
    python_exe = str(PYTHON_EXE if PYTHON_EXE.exists() else sys.executable)
    args = run_cli_args(common_args, family_args, spec)
    cmd = [
        python_exe,
        str(PROJECT_ROOT / "run_main.py"),
        *args,
    ]
    print(f"[run_start] {spec['family']} | {spec['model']} | {spec['name']}")
    env = dict(os.environ)
    env.setdefault("PYTHONWARNINGS", "ignore")
    completed = subprocess.run(cmd, cwd=PROJECT_ROOT, env=env)
    print(f"[run_done] {spec['family']} | {spec['model']} | {spec['name']} | returncode={completed.returncode}")
    return completed.returncode


def run_group(output_dir, payload, common_args, runs):
    write_group_config(output_dir, payload)
    print(f"[group_start] {payload['group_name']} | runs={len(runs)}")
    for spec in runs:
        family_args = DEEP_TRAIN_ARGS if spec["family"] == "deep" else LLM_TRAIN_ARGS
        result_dirs, completed = completed_result_dirs(common_args, family_args, spec)
        if len(completed) == len(result_dirs):
            dirs = "; ".join(str(path) for path in result_dirs)
            print(f"[run_skip] {spec['family']} | {spec['model']} | {spec['name']} | completed={dirs}")
            continue
        rc = run_spec(common_args, family_args, spec)
        if rc != 0:
            print(f"[group_failed] {spec['family']} | {spec['model']} | {spec['name']}")
            return rc
    print(f"[group_done] {payload['group_name']}")
    return 0


def all_runs():
    runs = []
    for spec in DEEP_RUNS:
        runs.append({"family": "deep", **spec})
    for spec in LLM_RUNS:
        runs.append({"family": "llm", **spec})
    return runs

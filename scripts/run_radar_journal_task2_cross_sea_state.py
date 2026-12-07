import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from radar_experiment_runner import (
    DEEP_RUNS,
    LLM_RUNS,
    PROJECT_ROOT,
    RADAR_JOURNAL_COMMON_RANGE_BINS,
    run_group,
)


AVAILABLE_SEA_STATES = [4, 5]
EXCLUDED_SEA_STATES = [2, 3]
MISSING_OFFICIAL_SAME_FORMAT_SEA_STATES = [1]

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "radar_journal_cross_sea_state_ss45_t64_p512"

GROUP_NAME = "radar_journal_cross_sea_state_ss45"
GROUP_NOTE = (
    "Task 2: high-sea-state cross-condition generalization. Train on Radar Journal sea state "
    "4 or 5 and test on the other high sea state."
)
PROTOCOL = (
    "Sea states 4 and 5 use the same 11 reviewed pure-clutter range bins. "
    "Training and checkpoint selection use only the source sea state selected by "
    "radar_journal_sea_states, with a chronological train/val split. The external test set is "
    "loaded from radar_journal_all_sea_states and filtered to the other high sea state with "
    "split_mode=all. "
    "External tests reuse the training scaler to avoid target-condition normalization leakage. "
    "This experiment intentionally excludes sea states 2 and 3 because the selected records "
    "show negligible temporal correlation under the current instantaneous-amplitude target. "
    "Sea state 1 has no same-format official sample."
)

COMMON_ARGS = [
    "--data", "RadarJournal",
    "--root_path", "./dataset/sea_clutter/",
    "--data_path", "radar_journal_all_sea_states",
    "--features", "S",
    "--target", "amplitude",
    "--enc_in", "1",
    "--dec_in", "1",
    "--c_out", "1",
    "--target_idx", "0",
    "--freq", "h",
    "--seq_len", "64",
    "--label_len", "64",
    "--pred_len", "512",
    "--train_stride", "10",
    "--predict_stride", "10",
    "--clutter_only", "1",
    "--scaler_type", "minmax",
    "--radar_journal_feature_set", "iq_history",
    "--radar_journal_sequence_mode", "range_bin",
    "--radar_journal_split_mode", "time",
    "--radar_journal_train_ratio", "0.9",
    "--radar_journal_val_ratio", "0.1",
    "--radar_journal_split_context", "independent",
    "--radar_journal_roll_window", "16",
    "--radar_journal_lag_list", "1,2,3,5,10,20",
    "--radar_journal_range_bins", RADAR_JOURNAL_COMMON_RANGE_BINS,
    "--radar_journal_recursive_data", "1",
    "--external_eval_use_train_scaler", "1",
    "--external_test_data", "RadarJournal",
    "--external_test_root_path", "./dataset/sea_clutter/",
    "--external_test_data_path", "radar_journal_all_sea_states",
    "--external_test_split_mode", "all",
    "--external_test_range_bins", RADAR_JOURNAL_COMMON_RANGE_BINS,
    "--external_test_flag", "test",
    "--save_full_curve_fig", "1",
    "--full_curve_inverse", "0",
    "--full_curve_test_horizon_indices", "0,31,63,127,255,511",
    "--save_log", "1",
    "--log_interval", "100",
    "--early_stop_warmup_epochs", "20",
    "--early_stop_patience", "10",
    "--early_stop_min_delta", "0.000001",
    "--output_dir", "./outputs/radar_journal_cross_sea_state_ss45_t64_p512",
    "--model_id", "RadarJournal_CrossSeaState_SS45",
    "--radar_task_name", "cross_sea_state",
    "--radar_task_split_unit", "sea_state",
    "--radar_task_generalization", "train_one_high_sea_state_test_other_high_sea_state",
]


def build_runs():
    runs = []
    for train_sea_state in AVAILABLE_SEA_STATES:
        target_sea_states = [item for item in AVAILABLE_SEA_STATES if item != train_sea_state]
        target_text = ",".join(str(item) for item in target_sea_states)
        target_name = "".join(str(item) for item in target_sea_states)
        group_args = [
            "--data_path", f"radar_journal_all_sea_states/sea_state{train_sea_state}",
            "--radar_journal_sea_states", str(train_sea_state),
            "--external_test_sea_states", target_text,
            "--model_id", f"RadarJournal_CrossSeaState_TrainSS{train_sea_state}_TestSS{target_name}",
            "--radar_task_prompt", (
                f"Train on RadarJournal sea state {train_sea_state} and test on sea states {target_text}. "
                "This is sea-condition domain generalization; amplitude scale, burstiness, and "
                "fluctuation statistics may shift, so emphasize robust temporal patterns."
            ),
        ]
        group_name = f"train_ss{train_sea_state}_test_ss{target_name}"
        for spec in DEEP_RUNS:
            runs.append(
                {
                    "family": "deep",
                    **spec,
                    "name": f"{group_name}_{spec['name']}",
                    "train_sea_state": train_sea_state,
                    "test_sea_states": target_sea_states,
                    "extra_args": [*spec.get("extra_args", []), *group_args],
                }
            )
        for spec in LLM_RUNS:
            runs.append(
                {
                    "family": "llm",
                    **spec,
                    "name": f"{group_name}_{spec['name']}",
                    "train_sea_state": train_sea_state,
                    "test_sea_states": target_sea_states,
                    "extra_args": [*spec.get("extra_args", []), *group_args],
                }
            )
    return runs


def main():
    runs = build_runs()
    payload = {
        "group_name": GROUP_NAME,
        "note": GROUP_NOTE,
        "protocol": PROTOCOL,
        "common_args": COMMON_ARGS,
        "runs": runs,
        "available_sea_states": AVAILABLE_SEA_STATES,
        "excluded_sea_states": EXCLUDED_SEA_STATES,
        "missing_official_same_format_sea_states": MISSING_OFFICIAL_SAME_FORMAT_SEA_STATES,
    }
    return run_group(OUTPUT_DIR, payload, COMMON_ARGS, runs)


if __name__ == "__main__":
    raise SystemExit(main())

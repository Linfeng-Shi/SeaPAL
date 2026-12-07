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


OUTPUT_DIR = PROJECT_ROOT / "outputs" / "radar_journal_few_shot_ss45_3settings_t64_p512_train20_val20_test60"
AVAILABLE_SEA_STATES = [4, 5]
EXCLUDED_SEA_STATES = [2, 3]
MISSING_OFFICIAL_SAME_FORMAT_SEA_STATES = [1]

GROUP_NAME = "radar_journal_few_shot_ss45_3settings"
GROUP_NOTE = (
    "Task 4: few-shot RadarJournal training on sea states 4 and 5 as two single-state settings "
    "and one combined setting, with train/val/test=0.20/0.20/0.60."
)
PROTOCOL = (
    "Each run filters RadarJournal CSVs by one pre-defined sea_state setting and the same 11 "
    "reviewed pure-clutter range bins. The loader uses "
    "the chronological time split inside every source_file/range_bin sequence with "
    "train_ratio=0.2 and val_ratio=0.2; the remaining 60% is held out for final testing. "
    "Checkpoint selection uses only the validation split, and run_main.py restores the "
    "validation-best checkpoint before evaluating the test split. Scalers are fit only on the "
    "20% training rows of the selected combination. This experiment intentionally uses only "
    "sea states 4 and 5, whose selected records retain measurable temporal correlation under "
    "the current instantaneous-amplitude target."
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
    "--radar_journal_train_ratio", "0.2",
    "--radar_journal_val_ratio", "0.2",
    "--radar_journal_split_context", "independent",
    "--radar_journal_roll_window", "16",
    "--radar_journal_lag_list", "1,2,3,5,10,20",
    "--radar_journal_range_bins", RADAR_JOURNAL_COMMON_RANGE_BINS,
    "--radar_journal_recursive_data", "1",
    "--save_full_curve_fig", "1",
    "--full_curve_inverse", "0",
    "--full_curve_test_horizon_indices", "0,31,63,127,255,511",
    "--save_log", "1",
    "--log_interval", "100",
    "--early_stop_warmup_epochs", "20",
    "--early_stop_patience", "10",
    "--early_stop_min_delta", "0.000001",
    "--output_dir", "./outputs/radar_journal_few_shot_ss45_3settings_t64_p512_train20_val20_test60",
    "--model_id", "RadarJournal_FewShot_SS45_3Settings_Train20Val20Test60",
    "--radar_task_name", "few_shot_ss45_3settings",
    "--radar_task_split_unit", "predefined_sea_state_setting_time_split",
    "--radar_task_generalization", "limited_training_rows_with_validation_and_test_holdout",
]


def sea_state_combinations():
    return [(item,) for item in AVAILABLE_SEA_STATES] + [tuple(AVAILABLE_SEA_STATES)]


def combo_name(combo):
    return "ss" + "_".join(str(item) for item in combo)


def build_runs():
    runs = []
    for combo in sea_state_combinations():
        combo_text = ",".join(str(item) for item in combo)
        prefix = combo_name(combo)
        for spec in DEEP_RUNS:
            runs.append(
                {
                    "family": "deep",
                    **spec,
                    "name": f"{prefix}_{spec['name']}",
                    "extra_args": [
                        *spec.get("extra_args", []),
                        "--radar_journal_sea_states", combo_text,
                        "--radar_task_prompt", (
                            f"Few-shot RadarJournal amplitude forecasting on the high-sea-state 3-setting protocol "
                            f"sea-state setting {combo_text}. "
                            "Only the earliest 20% training portion is observed, with later 20% validation and 60% "
                            "test holdouts. Emphasize adaptation from limited temporal coverage and avoid "
                            "overfitting the short training segment."
                        ),
                    ],
                }
            )
        for spec in LLM_RUNS:
            runs.append(
                {
                    "family": "llm",
                    **spec,
                    "name": f"{prefix}_{spec['name']}",
                    "extra_args": [
                        *spec.get("extra_args", []),
                        "--radar_journal_sea_states", combo_text,
                        "--radar_task_prompt", (
                            f"Few-shot RadarJournal amplitude forecasting on the high-sea-state 3-setting protocol "
                            f"sea-state setting {combo_text}. "
                            "Only the earliest 20% training portion is observed, with later 20% validation and 60% "
                            "test holdouts. Emphasize adaptation from limited temporal coverage and avoid "
                            "overfitting the short training segment."
                        ),
                    ],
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

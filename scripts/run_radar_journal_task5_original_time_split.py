import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from radar_experiment_runner import (
    PROJECT_ROOT,
    all_runs,
    run_group,
)


OUTPUT_DIR = PROJECT_ROOT / "outputs" / "radar_journal_task5_original_time_split_t64_p512"

GROUP_NAME = "radar_journal_task5_original_time_split"
GROUP_NOTE = (
    "Task 5: original RadarJournal 2022 sea-state-5 baseline protocol with the "
    "same unified radar_experiment_runner.py entry pattern as the other tasks."
)
PROTOCOL = (
    "The split is the original chronological split inside each source_file/range_bin sequence: "
    "train/val/test=0.70/0.15/0.15. Deep baselines and task-adapted LLM baselines are launched "
    "from one task-style entry while preserving the original shared RadarJournal sea-state-5 "
    "HH amplitude forecasting configuration."
)

COMMON_ARGS = [
    "--data", "RadarJournal",
    "--root_path", "./dataset/sea_clutter/",
    "--data_path", (
        "radar_journal_all_sea_states/sea_state5/20221112180016_stare_HH/"
        "radar_journal_2022_20221112180016_HH_T1_seaclutter.csv"
    ),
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
    "--radar_journal_train_ratio", "0.6",
    "--radar_journal_val_ratio", "0.1",
    "--radar_journal_split_context", "independent",
    "--radar_journal_roll_window", "16",
    "--radar_journal_lag_list", "1,2,3,5,10,20",
    "--save_full_curve_fig", "1",
    "--full_curve_inverse", "0",
    "--full_curve_test_horizon_indices", "0,31,63,127,255,511",
    "--save_log", "1",
    "--log_interval", "100",
    "--early_stop_warmup_epochs", "20",
    "--early_stop_patience", "10",
    "--early_stop_min_delta", "0.000001",
    "--output_dir", "./outputs/radar_journal_task5_original_time_split_t64_p512",
    "--model_id", "RadarJournal2022_HH_Task5OriginalTimeSplit",
    "--radar_task_name", "original_time_split",
    "--radar_task_split_unit", "chronological_time",
    "--radar_task_generalization", "in_domain_temporal_extrapolation",
    "--radar_task_prompt", (
        "Use the original chronological split within each source_file/range_bin sequence. "
        "Training, validation, and test are ordered in time under the same sea state and source "
        "condition. Emphasize in-domain temporal extrapolation of amplitude dynamics."
    ),
]


def main():
    runs = all_runs()
    payload = {
        "group_name": GROUP_NAME,
        "note": GROUP_NOTE,
        "protocol": PROTOCOL,
        "common_args": COMMON_ARGS,
        "runs": runs,
    }
    return run_group(OUTPUT_DIR, payload, COMMON_ARGS, runs)


if __name__ == "__main__":
    raise SystemExit(main())

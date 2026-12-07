import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from radar_experiment_runner import (
    PROJECT_ROOT,
    all_runs,
    run_group,
)


OUTPUT_DIR = PROJECT_ROOT / "outputs" / "radar_journal_2022_cross_range_bin_t64_p512"

GROUP_NAME = "radar_journal_2022_cross_range_bin"
GROUP_NOTE = (
    "Task 1: cross-range-bin generalization on "
    "radar_journal_2022_20221112180016_HH_T1_seaclutter.csv."
)
PROTOCOL = (
    "The split unit is the complete range_bin sequence, not chronological rows. "
    "The RadarJournal loader randomly partitions unique range bins with seed 2026 into "
    "train/val/test=0.70/0.15/0.15, fits the scaler only on training range bins, "
    "and evaluates validation/test on held-out range bins."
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
    "--radar_journal_split_mode", "range_bin",
    "--radar_journal_split_seed", "2026",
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
    "--output_dir", "./outputs/radar_journal_2022_cross_range_bin_t64_p512",
    "--model_id", "RadarJournal2022_HH_CrossRangeBin",
    "--radar_task_name", "cross_range_bin",
    "--radar_task_split_unit", "range_bin",
    "--radar_task_generalization", "held_out_range_bins_same_source_and_sea_state",
    "--radar_task_prompt", (
        "Train on selected range-bin amplitude sequences and evaluate on held-out range bins "
        "from the same RadarJournal source file and sea state. Emphasize range-bin generalization "
        "and temporal fluctuation patterns rather than memorizing absolute range identity."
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

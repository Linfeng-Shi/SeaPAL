import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from radar_experiment_runner import (
    PROJECT_ROOT,
    all_runs,
    run_group,
)


OUTPUT_DIR = PROJECT_ROOT / "outputs" / "radar_journal_train_radar_val_ipix_test_t64_p512"

GROUP_NAME = "radar_journal_train_radar_val_ipix_test"
GROUP_NOTE = "Task 3: train on RadarJournal data, select checkpoints on RadarJournal validation, and test on IPIX."
PROTOCOL = (
    "Training data are RadarJournal sea-state-5 HH amplitude sequences. Checkpoint selection uses "
    "only the RadarJournal validation split. After training, run_main.py restores the validation-best "
    "checkpoint and evaluates it on all available IPIX clean VV CSV sequences loaded with split_mode=all. "
    "RadarJournal and IPIX each use their own minmax scaler because their range resolution, "
    "sampling setup, and amplitude scale are dataset-specific."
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
    "--external_eval_use_train_scaler", "0",
    "--external_test_data", "IPIX",
    "--external_test_root_path", "./dataset/sea_clutter/IPIX_Dartmouth/",
    "--external_test_data_path", "csv_vv_ipix_clean",
    "--external_test_split_mode", "all",
    "--external_test_flag", "test",
    "--external_test_features", "S",
    "--external_test_target", "amplitude",
    "--save_full_curve_fig", "1",
    "--full_curve_inverse", "0",
    "--full_curve_test_horizon_indices", "0,31,63,127,255,511",
    "--save_log", "1",
    "--log_interval", "100",
    "--early_stop_warmup_epochs", "20",
    "--early_stop_patience", "10",
    "--early_stop_min_delta", "0.000001",
    "--output_dir", "./outputs/radar_journal_train_radar_val_ipix_test_t64_p512",
    "--model_id", "RadarJournalTrain_RadarVal_IPIXTest",
    "--radar_task_name", "cross_dataset_ipix_test",
    "--radar_task_split_unit", "dataset",
    "--radar_task_generalization", "radarjournal_train_radarjournal_val_ipix_test",
    "--radar_task_prompt", (
        "Train and select checkpoints on RadarJournal HH sea-clutter amplitude, then test on "
        "IPIX VV sea-clutter amplitude. This is cross-dataset and cross-sensor transfer with "
        "possible scale, sampling, polarization, and acquisition-condition shifts. Emphasize "
        "domain-robust temporal amplitude patterns rather than dataset-specific scale."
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

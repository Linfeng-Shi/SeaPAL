SMALL_LLM_MODEL_DEFAULTS = {
    "llm_model": "GPT2",
    "llm_model_path": "./hf/gpt2",
    "llm_dim": 768,
    "llm_layers": 12,
}

RADAR_JOURNAL_COMMON_RANGE_BINS = "150,200,250,300,350,400,500,550,650,700,750"

RADAR_JOURNAL_LLM_SHARED_DEFAULTS = {
    **SMALL_LLM_MODEL_DEFAULTS,
    "radar_journal_feature_set": "iq_history",
    "radar_journal_train_ratio": 0.7,
    "radar_journal_val_ratio": 0.15,
    "radar_journal_sequence_mode": "range_bin",
    "radar_journal_split_mode": "time",
    "radar_journal_split_seed": 2026,
    "radar_journal_split_context": "independent",
    "radar_journal_roll_window": 16,
    "radar_journal_lag_list": "1,2,3,5,10,20",
    "radar_journal_range_bins": "",
    "radar_journal_sea_states": "",
    "radar_journal_exclude_sea_states": "",
    "radar_journal_source_files": "",
    "radar_journal_exclude_source_files": "",
    "radar_journal_recursive_data": 0,
    "clutter_only": 1,
    "scaler_type": "minmax",
    "enc_in": 18,
    "target_idx": 0,
    "d_model": 128,
    "d_ff": 128,
    "batch_size": 32,
    "eval_batch_size": 2,
    "learning_rate": 0.0001,
    "lradj": "constant",
    "log_interval": 20,
    "prompt_domain": 1,
}

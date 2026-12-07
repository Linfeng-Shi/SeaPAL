from configs._base import RADAR_JOURNAL_LLM_SHARED_DEFAULTS


CONFIG = {
    "data": "RadarJournal",
    **RADAR_JOURNAL_LLM_SHARED_DEFAULTS,
    "model_id": "RadarJournal_TimeLLM_Target_Forecast",
    "model_comment": "TimeLLM-target",
    "features": "S",
    "enc_in": 1,
    "dec_in": 1,
    "c_out": 1,
    "target_idx": 0,
    "factor": 3,
    "d_model": 128,
    "d_ff": 128,
    "llm_adapter": "reprogramming",
    "llm_output_head": "flatten",
    "train_epochs": 50,
}

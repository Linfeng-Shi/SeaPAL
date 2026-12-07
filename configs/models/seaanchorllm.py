# SeaAnchorLLM support was removed with models/SeaAnchorLLM.py.
# Keep this file as a commented historical config stub so imports of
# configs.models.seaanchorllm resolve to an empty config instead of exposing a
# runnable model preset.
#
# from configs._base import RADAR_JOURNAL_LLM_SHARED_DEFAULTS
#
#
# CONFIG = {
#     "data": "RadarJournal",
#     **RADAR_JOURNAL_LLM_SHARED_DEFAULTS,
#     "model_id": "RadarJournal_SeaAnchorLLM_Context_Forecast",
#     "model_comment": "SeaAnchorLLM-hybrid-mlp",
#     "seq_len": 96,
#     "label_len": 48,
#     "pred_len": 48,
#     "d_model": 32,
#     "dec_in": 1,
#     "c_out": 1,
#     "factor": 3,
#     "train_epochs": 100,
#     "eval_batch_size": 8,
#     "adapter_hidden_dim": 128,
#     "anchor_tokens": "<AMP>,<SKEW>,<KURT>,<ACF>,<DOPPLER>",
# }

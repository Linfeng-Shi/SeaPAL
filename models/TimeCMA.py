"""
TimeCMA GPT-2 migration for the RadarJournal task.

Aligned with the official TimeCMA design: a time-series branch, a GPT-2
last-token prompt embedding branch, cross-modality alignment, and a
Transformer decoder/projection head.
"""

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import GPT2Model, GPT2Tokenizer

from models.radar_task_prompting import compact_task_prompt


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class RevIN(nn.Module):
    def __init__(self, num_features, eps=1e-5, affine=False):
        super().__init__()
        self.num_features = int(num_features)
        self.eps = float(eps)
        self.affine = bool(affine)
        if self.affine:
            self.affine_weight = nn.Parameter(torch.ones(self.num_features))
            self.affine_bias = nn.Parameter(torch.zeros(self.num_features))
        else:
            self.register_parameter("affine_weight", None)
            self.register_parameter("affine_bias", None)
        self._mean = None
        self._stdev = None

    def forward(self, x, mode):
        if mode == "norm":
            if not torch.isfinite(x).all():
                raise FloatingPointError("TimeCMA RevIN received non-finite input values.")
            self._mean = x.mean(dim=1, keepdim=True).detach()
            variance = torch.var(x, dim=1, keepdim=True, unbiased=False).clamp_min(0.0)
            self._stdev = torch.sqrt(variance + self.eps).detach()
            x = (x - self._mean) / self._stdev
            if self.affine:
                x = x * self.affine_weight + self.affine_bias
            return x
        if mode == "denorm":
            if self._mean is None or self._stdev is None:
                raise RuntimeError("RevIN denorm called before norm.")
            if self.affine:
                x = (x - self.affine_bias) / (self.affine_weight + self.eps * self.eps)
            return x * self._stdev + self._mean
        raise NotImplementedError(f"Unsupported RevIN mode: {mode}")


class CrossModalAlignment(nn.Module):
    def __init__(self, d_model, d_ff=32, dropout=0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(
            embed_dim=int(d_model),
            num_heads=1,
            dropout=float(dropout),
            batch_first=True,
        )
        self.norm_attn = nn.LayerNorm(int(d_model))
        self.norm_ffn = nn.LayerNorm(int(d_model))
        self.dropout = nn.Dropout(float(dropout))
        self.ffn = nn.Sequential(
            nn.Linear(int(d_model), int(d_ff)),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(int(d_ff), int(d_model)),
        )

    def forward(self, q, k, v):
        q_norm = self.norm_attn(q)
        k_norm = self.norm_attn(k)
        v_norm = self.norm_attn(v)
        attn_out, _ = self.attn(q_norm, k_norm, v_norm, need_weights=False)
        q = q + self.dropout(torch.tanh(attn_out))
        q = q + self.dropout(torch.tanh(self.ffn(self.norm_ffn(q))))
        return q


class Model(nn.Module):
    @staticmethod
    def _resolve_model_path(path_or_name):
        path_or_name = str(path_or_name or "./hf/gpt2")
        path = Path(path_or_name)
        if path.is_absolute():
            return str(path)
        repo_path = PROJECT_ROOT / path
        if repo_path.exists():
            return str(repo_path)
        return path_or_name

    @staticmethod
    def _fit_heads(d_model, requested_heads):
        d_model = int(d_model)
        requested_heads = max(1, int(requested_heads))
        for heads in range(min(requested_heads, d_model), 0, -1):
            if d_model % heads == 0:
                return heads
        return 1

    def __init__(self, configs):
        super().__init__()
        self.task_name = getattr(configs, "task_name", "long_term_forecast")
        self.seq_len = int(configs.seq_len)
        self.pred_len = int(configs.pred_len)
        self.num_nodes = int(getattr(configs, "enc_in", 1))
        self.channel = int(getattr(configs, "timecma_channel", getattr(configs, "d_model", 64)))
        self.d_ff = int(getattr(configs, "timecma_d_ff", getattr(configs, "d_ff", 64)))
        self.dropout = float(getattr(configs, "timecma_dropout", getattr(configs, "dropout", 0.1)))
        self.e_layers = int(getattr(configs, "timecma_e_layers", getattr(configs, "e_layers", 1)))
        self.d_layers = int(getattr(configs, "timecma_d_layers", getattr(configs, "d_layers", 1)))
        self.heads = self._fit_heads(self.channel, getattr(configs, "timecma_heads", getattr(configs, "n_heads", 8)))
        self.prompt_precision = int(getattr(configs, "timecma_prompt_precision", 5))
        self.prompt_max_length = int(getattr(configs, "timecma_prompt_max_length", 256))
        self.use_timestamp_prompt = bool(int(getattr(configs, "timecma_use_timestamp_prompt", getattr(configs, "use_time_mark", 1))))
        self.use_alignment_loss = bool(int(getattr(configs, "timecma_use_alignment_loss", 1)))
        self.alignment_coef = float(getattr(configs, "timecma_alignment_coef", 0.01))
        self.use_prompt_fusion = bool(int(getattr(configs, "timecma_prompt_fusion", 1)))
        self.prompt_fusion_init = float(getattr(configs, "timecma_prompt_fusion_init", 0.1))
        self.task_name_text = str(getattr(configs, "radar_task_name", "") or "radar amplitude forecasting")
        self.task_prompt = str(getattr(configs, "radar_task_prompt", "") or "")
        self.split_unit = str(getattr(configs, "radar_task_split_unit", "") or "")
        self.generalization = str(getattr(configs, "radar_task_generalization", "") or "")
        self.task_objective_prompt = compact_task_prompt(
            self.task_name_text,
            self.split_unit,
            self.generalization,
            self.task_prompt,
            include_context=True,
            max_context_chars=160,
        )
        self.domain_description = str(
            getattr(
                configs,
                "timecma_domain_description",
                "RadarJournal HH sea-clutter amplitude sequence.",
            )
        )
        self.last_aux_loss = None

        llm_path = self._resolve_model_path(getattr(configs, "llm_model_path", "./hf/gpt2"))
        self.tokenizer = GPT2Tokenizer.from_pretrained(llm_path)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.prompt_llm = GPT2Model.from_pretrained(llm_path)
        self.prompt_llm.config.output_attentions = False
        self.prompt_llm.config.output_hidden_states = False
        self.prompt_llm.config.use_cache = False
        self.d_llm = int(self.prompt_llm.wte.weight.shape[1])
        for param in self.prompt_llm.parameters():
            param.requires_grad = False
        self.prompt_llm.eval()

        self.normalize_layers = RevIN(self.num_nodes, affine=False)
        self.length_to_feature = nn.Linear(self.seq_len, self.channel)

        ts_layer = nn.TransformerEncoderLayer(
            d_model=self.channel,
            nhead=self.heads,
            dim_feedforward=max(self.d_ff, self.channel),
            dropout=self.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.ts_encoder = nn.TransformerEncoder(ts_layer, num_layers=max(1, self.e_layers))

        prompt_heads = self._fit_heads(self.d_llm, getattr(configs, "timecma_prompt_heads", 8))
        prompt_layer = nn.TransformerEncoderLayer(
            d_model=self.d_llm,
            nhead=prompt_heads,
            dim_feedforward=max(int(getattr(configs, "timecma_prompt_d_ff", self.d_llm)), self.d_llm),
            dropout=self.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.prompt_encoder = nn.TransformerEncoder(prompt_layer, num_layers=max(1, self.e_layers))
        self.prompt_to_channel = nn.Linear(self.d_llm, self.channel)
        self.prompt_fusion_gate = nn.Parameter(torch.tensor(self.prompt_fusion_init))
        self.cross = CrossModalAlignment(
            d_model=self.num_nodes,
            d_ff=max(1, int(getattr(configs, "timecma_cross_d_ff", self.d_ff))),
            dropout=self.dropout,
        )

        dec_layer = nn.TransformerDecoderLayer(
            d_model=self.channel,
            nhead=self.heads,
            dim_feedforward=max(self.d_ff, self.channel),
            dropout=self.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=max(1, self.d_layers))
        self.c_to_length = nn.Linear(self.channel, self.pred_len, bias=True)

    def train(self, mode=True):
        super().train(mode)
        self.prompt_llm.eval()
        return self

    def _format_values(self, series):
        precision = max(1, self.prompt_precision)
        return ", ".join(f"{float(value):.{precision}g}" for value in series)

    def _mark_summary(self, x_mark_enc, x_mark_dec, batch_id):
        if not self.use_timestamp_prompt or x_mark_enc is None:
            return ""
        enc = x_mark_enc.detach().float().cpu()
        dec = x_mark_dec.detach().float().cpu() if x_mark_dec is not None else None
        enc_row = enc[batch_id]
        pos_start = float(enc_row[0, 0]) if enc_row.numel() else 0.0
        pos_end = float(enc_row[-1, 0]) if enc_row.numel() else pos_start
        phase_sin = float(enc_row[:, 1].mean()) if enc_row.shape[-1] > 1 else 0.0
        phase_cos = float(enc_row[:, 2].mean()) if enc_row.shape[-1] > 2 else 0.0
        step_start = float(enc_row[0, 3]) if enc_row.shape[-1] > 3 else 0.0
        step_end = float(enc_row[-1, 3]) if enc_row.shape[-1] > 3 else step_start
        forecast_text = ""
        if dec is not None and dec.shape[1] > 0:
            future = dec[batch_id, -self.pred_len:, :]
            if future.numel():
                forecast_text = (
                    f" Future relative time spans {float(future[0, 0]):.{self.prompt_precision}g} "
                    f"to {float(future[-1, 0]):.{self.prompt_precision}g}."
                )
        return (
            f" Relative time spans {pos_start:.{self.prompt_precision}g} to {pos_end:.{self.prompt_precision}g}; "
            f"mean phase sin/cos is {phase_sin:.{self.prompt_precision}g}/{phase_cos:.{self.prompt_precision}g}; "
            f"step coordinate spans {step_start:.{self.prompt_precision}g} to {step_end:.{self.prompt_precision}g}."
            f"{forecast_text}"
        )

    def _time_range_text(self, x_mark_enc, batch_id):
        if x_mark_enc is None:
            return "the first observed radar step to the last observed radar step"
        enc = x_mark_enc.detach().float().cpu()
        enc_row = enc[batch_id]
        if enc_row.numel() == 0:
            return "the first observed radar step to the last observed radar step"
        start = float(enc_row[0, 0])
        end = float(enc_row[-1, 0])
        return f"relative time {start:.{self.prompt_precision}g} to {end:.{self.prompt_precision}g}"

    def _build_prompts(self, x_enc, x_mark_enc=None, x_mark_dec=None):
        x_cpu = x_enc.detach().float().cpu()
        prompts = []
        for batch_id in range(x_cpu.shape[0]):
            for node_id in range(x_cpu.shape[2]):
                values = x_cpu[batch_id, :, node_id]
                trend = float(values[-1] - values[0])
                values_str = self._format_values(values.tolist())
                time_text = self._mark_summary(x_mark_enc, x_mark_dec, batch_id)
                time_range = self._time_range_text(x_mark_enc, batch_id)
                prompts.append(
                    f"For {self.domain_description} channel {node_id}, from {time_range}, "
                    f"the values were {values_str} every radar step. "
                    f"The total trend value was {trend:.{self.prompt_precision}g}. "
                    f"{self.task_objective_prompt} {time_text}"
                )
        return prompts

    def _prompt_embeddings(self, x_enc, x_mark_enc=None, x_mark_dec=None):
        prompts = self._build_prompts(x_enc, x_mark_enc, x_mark_dec)
        tokens = self.tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.prompt_max_length,
        )
        input_ids = tokens.input_ids.to(x_enc.device)
        attention_mask = tokens.attention_mask.to(x_enc.device)
        with torch.no_grad():
            self.prompt_llm.eval()
            hidden = self.prompt_llm(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_attentions=False,
                output_hidden_states=False,
                use_cache=False,
                return_dict=True,
            ).last_hidden_state
        last_positions = attention_mask.sum(dim=1).clamp_min(1) - 1
        last_token = hidden[torch.arange(hidden.shape[0], device=x_enc.device), last_positions]
        return last_token.reshape(x_enc.shape[0], self.num_nodes, self.d_llm)

    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        del x_dec
        self.last_aux_loss = None
        input_data = x_enc.float()
        input_data = self.normalize_layers(input_data, "norm")

        ts_tokens = input_data.permute(0, 2, 1)
        ts_tokens = self.length_to_feature(ts_tokens)
        ts_encoded = self.ts_encoder(ts_tokens)
        ts_encoded = F.layer_norm(ts_encoded, (self.channel,))

        prompt_tokens = self._prompt_embeddings(x_enc, x_mark_enc, x_mark_dec)
        prompt_tokens = self.prompt_encoder(prompt_tokens)
        prompt_tokens = F.layer_norm(prompt_tokens, (self.d_llm,))
        prompt_channel_repr = self.prompt_to_channel(prompt_tokens)
        prompt_channel_repr = F.layer_norm(prompt_channel_repr, (self.channel,))
        if self.training and self.use_alignment_loss and self.alignment_coef != 0.0:
            align = F.cosine_similarity(
                ts_encoded.float(),
                prompt_channel_repr.float(),
                dim=-1,
                eps=1e-6,
            ).mean()
            if not torch.isfinite(align):
                raise FloatingPointError("TimeCMA alignment loss became non-finite.")
            self.last_aux_loss = self.alignment_coef * (1.0 - align)
        if self.use_prompt_fusion:
            ts_encoded = ts_encoded + torch.sigmoid(self.prompt_fusion_gate) * prompt_channel_repr
        enc_out = ts_encoded.permute(0, 2, 1)
        prompt_tokens = prompt_tokens.permute(0, 2, 1)

        cross_out = self.cross(enc_out, prompt_tokens, prompt_tokens)
        dec_in = cross_out.permute(0, 2, 1)
        dec_in = F.layer_norm(dec_in, (self.channel,))
        dec_out = self.decoder(dec_in, dec_in)
        dec_out = F.layer_norm(dec_out, (self.channel,))
        dec_out = self.c_to_length(dec_out).permute(0, 2, 1)
        output = self.normalize_layers(dec_out, "denorm")
        if not torch.isfinite(output).all():
            raise FloatingPointError("TimeCMA forecast output became non-finite.")
        return output

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        del mask
        return self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)

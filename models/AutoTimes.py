"""
AutoTimes GPT-2 migration for the RadarJournal task.

Aligned with the official AutoTimes_Gpt2 implementation: frozen GPT-2,
time-series tokenizer/detokenizer over fixed token_len blocks, and recursive
chunk inference for horizons longer than one token.
"""

from pathlib import Path

import torch
import torch.nn as nn
from transformers import GPT2Tokenizer
from transformers.models.gpt2.modeling_gpt2 import GPT2Model

from models.radar_task_prompting import compact_task_prompt


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class MLP(nn.Module):
    def __init__(self, f_in, f_out, hidden_dim=512, hidden_layers=2, dropout=0.1, activation="tanh"):
        super().__init__()
        if int(hidden_layers) <= 0:
            self.layers = nn.Linear(f_in, f_out)
            return
        if activation == "relu":
            act = nn.ReLU()
        elif activation == "gelu":
            act = nn.GELU()
        else:
            act = nn.Tanh()
        layers = [nn.Linear(f_in, hidden_dim), act, nn.Dropout(dropout)]
        for _ in range(max(int(hidden_layers) - 2, 0)):
            layers += [nn.Linear(hidden_dim, hidden_dim), act, nn.Dropout(dropout)]
        layers += [nn.Linear(hidden_dim, f_out)]
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x)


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

    def __init__(self, configs):
        super().__init__()
        self.task_name = getattr(configs, "task_name", "long_term_forecast")
        self.seq_len = int(configs.seq_len)
        self.pred_len = int(configs.pred_len)
        self.token_len = max(1, int(getattr(configs, "autotimes_token_len", getattr(configs, "token_len", 32))))
        self.mix = bool(int(getattr(configs, "autotimes_mix_embeds", 0)))
        self.use_timestamp = bool(int(getattr(configs, "autotimes_use_timestamp", getattr(configs, "use_time_mark", 1))))
        self.use_task_prompt = bool(int(getattr(configs, "autotimes_use_task_prompt", getattr(configs, "use_task_prompt", 1))))
        self.official_metadata = bool(int(getattr(configs, "autotimes_official_metadata", 1)))
        self.prompt_max_length = max(1, int(getattr(configs, "autotimes_prompt_max_length", 64)))
        self.task_prompt = str(getattr(configs, "radar_task_prompt", "") or "")
        self.task_name_text = str(getattr(configs, "radar_task_name", "") or "radar amplitude forecasting")
        self.split_unit = str(getattr(configs, "radar_task_split_unit", "") or "time window")
        self.generalization = str(getattr(configs, "radar_task_generalization", "") or "temporal forecasting")
        self.task_objective_prompt = compact_task_prompt(
            self.task_name_text,
            self.split_unit,
            self.generalization,
            self.task_prompt,
            include_context=True,
            max_context_chars=120,
        )
        llm_path = self._resolve_model_path(getattr(configs, "llm_model_path", "./hf/gpt2"))
        self.gpt2 = GPT2Model.from_pretrained(llm_path)
        self.gpt2.config.output_attentions = False
        self.gpt2.config.output_hidden_states = False
        self.gpt2.config.use_cache = False
        self.tokenizer = GPT2Tokenizer.from_pretrained(llm_path) if self.use_task_prompt else None
        if self.tokenizer is not None and self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.hidden_dim_of_gpt2 = int(self.gpt2.wte.weight.shape[1])
        for param in self.gpt2.parameters():
            param.requires_grad = False

        hidden_layers = int(getattr(configs, "autotimes_mlp_hidden_layers", 2))
        hidden_dim = int(getattr(configs, "autotimes_mlp_hidden_dim", 512))
        dropout = float(getattr(configs, "autotimes_dropout", getattr(configs, "dropout", 0.1)))
        activation = str(getattr(configs, "autotimes_mlp_activation", "tanh"))
        if hidden_layers == 0:
            self.encoder = nn.Linear(self.token_len, self.hidden_dim_of_gpt2)
            self.decoder = nn.Linear(self.hidden_dim_of_gpt2, self.token_len)
        else:
            self.encoder = MLP(self.token_len, self.hidden_dim_of_gpt2, hidden_dim, hidden_layers, dropout, activation)
            self.decoder = MLP(self.hidden_dim_of_gpt2, self.token_len, hidden_dim, hidden_layers, dropout, activation)
        if self.mix:
            self.add_scale = nn.Parameter(torch.ones([]))
        else:
            self.register_parameter("add_scale", None)
        self.timestamp_projection = nn.Linear(4, self.hidden_dim_of_gpt2) if self.use_timestamp else None
        self.timestamp_scale = nn.Parameter(torch.tensor(0.1)) if self.use_timestamp else None
        self.prompt_scale = nn.Parameter(torch.tensor(0.1)) if self.use_task_prompt else None

    def _pad_to_token_len(self, x):
        remainder = x.shape[1] % self.token_len
        if remainder == 0:
            return x, 0
        pad_len = self.token_len - remainder
        pad = x[:, -1:, :].repeat(1, pad_len, 1)
        return torch.cat([x, pad], dim=1), pad_len

    def _pad_mark_to_length(self, x_mark, target_len):
        if x_mark is None:
            return None
        if x_mark.shape[1] >= target_len:
            return x_mark[:, :target_len, :4]
        pad_len = target_len - x_mark.shape[1]
        if x_mark.shape[1] > 0:
            pad = x_mark[:, -1:, :4].repeat(1, pad_len, 1)
        else:
            pad = torch.zeros(x_mark.shape[0], pad_len, 4, device=x_mark.device, dtype=x_mark.dtype)
        return torch.cat([x_mark[:, :, :4], pad], dim=1)

    def _token_timestamp_embedding(self, x_mark, batch_size, n_vars, token_count):
        if self.timestamp_projection is None or x_mark is None:
            return None
        mark = self._pad_mark_to_length(x_mark.float(), token_count * self.token_len)
        mark = mark.reshape(batch_size, token_count, self.token_len, 4).mean(dim=2)
        mark = self.timestamp_projection(mark)
        return mark.repeat_interleave(n_vars, dim=0)

    def _mark_text(self, x_mark):
        if x_mark is None or not self.official_metadata:
            return ""
        mark = x_mark.detach().float()
        if mark.numel() == 0:
            return ""
        first = mark[:, 0, :4].mean(dim=0)
        last = mark[:, -1, :4].mean(dim=0)
        return (
            f"Relative input time moves from {float(first[0]):.4g} to {float(last[0]):.4g}; "
            f"phase changes from sin/cos {float(first[1]):.4g}/{float(first[2]):.4g} "
            f"to {float(last[1]):.4g}/{float(last[2]):.4g}; "
            f"step coordinate moves from {float(first[3]):.4g} to {float(last[3]):.4g}."
        )

    def _prompt_embedding(self, device, batch_size, n_vars, x_mark=None):
        if self.tokenizer is None:
            return None
        if self.official_metadata:
            prompt_text = (
                f"Dataset: RadarJournal sea-clutter amplitude. "
                f"Task: {self.task_name_text}. {self.task_objective_prompt} "
                f"Input length: {self.seq_len}. Forecast horizon: {self.pred_len}. "
                f"{self._mark_text(x_mark)}"
            ).strip()
        else:
            prompt_text = (
                f"Task: {self.task_name_text}. {self.task_objective_prompt} "
                f"Forecast the next {self.pred_len} amplitude steps from {self.seq_len} historical steps."
            ).strip()
        tokens = self.tokenizer(
            [prompt_text],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.prompt_max_length,
        )
        input_ids = tokens.input_ids.to(device)
        prompt = self.gpt2.get_input_embeddings()(input_ids)
        prompt = prompt.repeat(batch_size * n_vars, 1, 1)
        return self.prompt_scale * prompt if self.prompt_scale is not None else prompt

    def _forecast_one_token(self, x_enc, x_mark_enc=None):
        means = x_enc.mean(1, keepdim=True).detach()
        x_norm = x_enc - means
        stdev = torch.sqrt(torch.var(x_norm, dim=1, keepdim=True, unbiased=False) + 1e-5)
        x_norm = x_norm / stdev

        bs, _, n_vars = x_norm.shape
        x_flat = x_norm.permute(0, 2, 1).reshape(bs * n_vars, -1)
        fold_out = x_flat.unfold(dimension=-1, size=self.token_len, step=self.token_len)
        times_embeds = self.encoder(fold_out)
        timestamp = self._token_timestamp_embedding(x_mark_enc, bs, n_vars, times_embeds.shape[1])
        if timestamp is not None:
            times_embeds = times_embeds + self.timestamp_scale * timestamp
        if self.mix and x_mark_enc is not None:
            mark = x_mark_enc[:, :times_embeds.shape[1], :]
            if mark.shape[-1] == times_embeds.shape[-1]:
                mark = mark.reshape(bs, 1, mark.shape[1], mark.shape[2]).repeat(1, n_vars, 1, 1)
                mark = mark.reshape(bs * n_vars, mark.shape[2], mark.shape[3])
                times_embeds = times_embeds / times_embeds.norm(dim=2, keepdim=True).clamp_min(1e-6)
                mark = mark / mark.norm(dim=2, keepdim=True).clamp_min(1e-6)
                times_embeds = times_embeds + self.add_scale * mark

        prompt = self._prompt_embedding(x_enc.device, bs, n_vars, x_mark_enc)
        if prompt is not None:
            times_embeds = torch.cat([prompt.to(dtype=times_embeds.dtype), times_embeds], dim=1)
        outputs = self.gpt2(
            inputs_embeds=times_embeds,
            output_attentions=False,
            output_hidden_states=False,
            use_cache=False,
            return_dict=True,
        ).last_hidden_state
        dec_out = self.decoder(outputs).reshape(bs, n_vars, -1).permute(0, 2, 1)
        dec_out = dec_out * stdev[:, 0, :].unsqueeze(1).repeat(1, dec_out.shape[1], 1)
        dec_out = dec_out + means[:, 0, :].unsqueeze(1).repeat(1, dec_out.shape[1], 1)
        return dec_out[:, -self.token_len:, :]

    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        del x_dec
        current, _ = self._pad_to_token_len(x_enc.float())
        current_mark = self._pad_mark_to_length(x_mark_enc.float(), current.shape[1]) if x_mark_enc is not None else None
        future_mark = None
        if x_mark_dec is not None:
            future_mark = x_mark_dec[:, -self.pred_len:, :4].float()
        predictions = []
        cursor = 0
        while sum(block.shape[1] for block in predictions) < self.pred_len:
            next_block = self._forecast_one_token(current, current_mark)
            predictions.append(next_block)
            current = torch.cat([current[:, self.token_len:, :], next_block], dim=1)
            if current_mark is not None:
                if future_mark is not None:
                    block_mark = future_mark[:, cursor:cursor + self.token_len, :]
                    block_mark = self._pad_mark_to_length(block_mark, self.token_len)
                else:
                    block_mark = current_mark[:, -1:, :].repeat(1, self.token_len, 1)
                current_mark = torch.cat([current_mark[:, self.token_len:, :], block_mark], dim=1)
            cursor += self.token_len
        return torch.cat(predictions, dim=1)[:, :self.pred_len, :]

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        del mask
        return self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)

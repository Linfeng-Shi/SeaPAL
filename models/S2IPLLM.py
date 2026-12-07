"""
S2IP-LLM GPT-2 migration for the RadarJournal task.

Aligned with the official long-term S2IP-LLM pipeline: trend/seasonal/residual
decomposition, prompt-key top-k selection, GPT-2 hidden states, and similarity
regularization through sim_coef.
"""

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from transformers import GPT2Tokenizer
from transformers.models.gpt2.modeling_gpt2 import GPT2Model

from models.radar_task_prompting import task_anchor_phrases


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class PromptPool(nn.Module):
    def __init__(
        self,
        embed_dim=768,
        pool_size=1000,
        top_k=4,
        prompt_key_init="uniform",
        prompt_embeddings=None,
        prompt_trainable=False,
    ):
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.pool_size = int(pool_size)
        self.top_k = int(top_k)
        self.prompt_key_init = str(prompt_key_init)
        if prompt_embeddings is not None:
            prompt = torch.as_tensor(prompt_embeddings, dtype=torch.float32)
            if prompt.ndim != 2 or prompt.shape[-1] != self.embed_dim:
                raise ValueError("prompt_embeddings must have shape [pool_size, embed_dim].")
            self.pool_size = int(prompt.shape[0])
            self.prompt = nn.Parameter(prompt, requires_grad=bool(prompt_trainable))
        else:
            self.prompt = nn.Parameter(torch.randn(self.pool_size, self.embed_dim), requires_grad=False)
            if self.prompt_key_init == "zero":
                nn.init.zeros_(self.prompt)
            elif self.prompt_key_init == "gaussian":
                nn.init.normal_(self.prompt, mean=0.0, std=5.0)
            else:
                nn.init.uniform_(self.prompt, -5.0, 5.0)

    @staticmethod
    def l2_normalize(x, dim=None, eps=1e-12):
        return x * torch.rsqrt(torch.sum(x * x, dim=dim, keepdim=True).clamp_min(eps))

    def forward(self, x_embed, value_embed=None):
        x_embed_mean = torch.mean(x_embed, dim=1)
        prompt_norm = self.l2_normalize(self.prompt, dim=1)
        x_embed_norm = self.l2_normalize(x_embed_mean, dim=1)
        similarity = torch.matmul(x_embed_norm, prompt_norm.t())
        _, idx = torch.topk(similarity, k=min(self.top_k, self.pool_size), dim=1)
        batched_prompt = self.prompt[idx]
        selected_key = prompt_norm[idx]
        reduce_sim = torch.sum(selected_key * x_embed_norm.unsqueeze(1)) / x_embed.shape[0]
        if value_embed is None:
            value_embed = x_embed
        return {
            "prompted_embedding": torch.cat([batched_prompt, value_embed], dim=1),
            "similarity": similarity,
            "prompt_key": self.prompt,
            "reduce_sim": reduce_sim,
        }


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
        self.pred_len = int(configs.pred_len)
        self.seq_len = int(configs.seq_len)
        self.patch_size = int(getattr(configs, "s2ip_patch_size", getattr(configs, "patch_size", 16)))
        self.stride = int(getattr(configs, "s2ip_stride", getattr(configs, "stride", 8)))
        self.d_model = int(getattr(configs, "s2ip_d_model", 768))
        if self.d_model % 3 != 0:
            raise ValueError("S2IPLLM requires d_model divisible by 3 for trend/seasonal/residual projection.")
        self.patch_num = (self.seq_len - self.patch_size) // self.stride + 1
        self.padding_patch_layer = nn.ReplicationPad1d((0, self.stride))
        self.patch_num += 1
        self.trend_length = max(1, int(getattr(configs, "s2ip_trend_length", 24)))
        self.seasonal_length = max(1, int(getattr(configs, "s2ip_seasonal_length", 24)))
        self.prompt_length = max(1, int(getattr(configs, "s2ip_prompt_tokens", getattr(configs, "prompt_length", 4))))
        self.pool_size = max(self.prompt_length, int(getattr(configs, "s2ip_prompt_count", getattr(configs, "pool_size", 1000))))
        self.sim_coef = float(getattr(configs, "s2ip_sim_coef", -0.05))
        self.use_time_mark = bool(int(getattr(configs, "s2ip_use_time_mark", getattr(configs, "use_time_mark", 1))))
        self.use_semantic_anchors = bool(int(getattr(configs, "s2ip_use_semantic_anchors", 1)))
        self.prompt_trainable = bool(int(getattr(configs, "s2ip_prompt_trainable", 1)))
        self.anchor_max_length = max(1, int(getattr(configs, "s2ip_anchor_max_length", 24)))
        self.task_name_text = str(getattr(configs, "radar_task_name", "") or "radar amplitude forecasting")
        self.task_prompt = str(getattr(configs, "radar_task_prompt", "") or "")
        self.split_unit = str(getattr(configs, "radar_task_split_unit", "") or "")
        self.generalization = str(getattr(configs, "radar_task_generalization", "") or "")
        self.anchor_words = str(getattr(configs, "s2ip_anchor_words", "") or "")
        self.last_aux_loss = None

        llm_path = self._resolve_model_path(getattr(configs, "llm_model_path", "./hf/gpt2"))
        self.gpt2 = GPT2Model.from_pretrained(llm_path)
        self.gpt2.config.output_attentions = False
        self.gpt2.config.output_hidden_states = False
        self.gpt2.config.use_cache = False
        self.tokenizer = GPT2Tokenizer.from_pretrained(llm_path) if self.use_semantic_anchors else None
        if self.tokenizer is not None and self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.hidden_dim = int(self.gpt2.wte.weight.shape[1])
        self.in_layer = nn.Linear(self.patch_size * 3, self.d_model)
        self.out_layer = nn.Linear(int(self.d_model / 3 * (self.patch_num + self.prompt_length)), self.pred_len)
        semantic_prompts = self._build_semantic_prompt_embeddings() if self.use_semantic_anchors else None
        self.prompt_pool = PromptPool(
            embed_dim=self.hidden_dim,
            pool_size=self.pool_size,
            top_k=self.prompt_length,
            prompt_key_init=getattr(configs, "s2ip_prompt_init", "uniform"),
            prompt_embeddings=semantic_prompts,
            prompt_trainable=self.prompt_trainable,
        )
        if self.d_model != self.hidden_dim:
            self.to_llm = nn.Linear(self.d_model, self.hidden_dim)
            self.from_llm = nn.Linear(self.hidden_dim, self.d_model)
        else:
            self.to_llm = nn.Identity()
            self.from_llm = nn.Identity()
        self.mark_projection = nn.Linear(4, self.hidden_dim) if self.use_time_mark else None
        self.mark_scale = nn.Parameter(torch.tensor(0.1)) if self.use_time_mark else None
        self.semantic_query = nn.Sequential(
            nn.LayerNorm(self.hidden_dim),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )

        for name, param in self.gpt2.named_parameters():
            param.requires_grad = ("ln" in name or "wpe" in name)

    def _task_anchor_phrases(self):
        phrases = task_anchor_phrases(
            self.task_name_text,
            self.split_unit,
            self.generalization,
            self.task_prompt,
            self.anchor_words,
        )
        while len(phrases) < self.pool_size:
            phrases.append(phrases[len(phrases) % max(len(phrases), 1)])
        return phrases[:self.pool_size]

    def _build_semantic_prompt_embeddings(self):
        if self.tokenizer is None:
            return None
        phrases = self._task_anchor_phrases()
        tokens = self.tokenizer(
            phrases,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.anchor_max_length,
        )
        input_ids = tokens.input_ids
        attention = tokens.attention_mask.float().unsqueeze(-1)
        with torch.no_grad():
            embeddings = self.gpt2.get_input_embeddings()(input_ids)
            pooled = (embeddings * attention).sum(dim=1) / attention.sum(dim=1).clamp_min(1.0)
        return pooled.detach().float()

    def _patch_time_embedding(self, x_mark, batch_size, n_vars, patch_count):
        if self.mark_projection is None or x_mark is None:
            return None
        mark = x_mark[:, :, :4].float()
        if mark.shape[1] < self.seq_len:
            pad = mark[:, -1:, :].repeat(1, self.seq_len - mark.shape[1], 1)
            mark = torch.cat([mark, pad], dim=1)
        mark = mark[:, :self.seq_len, :]
        if self.stride > 0:
            pad = mark[:, -1:, :].repeat(1, self.stride, 1)
            mark = torch.cat([mark, pad], dim=1)
        mark = mark.unfold(dimension=1, size=self.patch_size, step=self.stride).mean(dim=-1)
        if mark.shape[1] < patch_count:
            pad = mark[:, -1:, :].repeat(1, patch_count - mark.shape[1], 1)
            mark = torch.cat([mark, pad], dim=1)
        mark = mark[:, :patch_count, :]
        mark = self.mark_projection(mark)
        return mark.repeat_interleave(n_vars, dim=0)

    def _moving_average(self, x, window):
        left = window // 2
        right = window - 1 - left
        padded = F.pad(x.unsqueeze(1), (left, right), mode="replicate")
        return F.avg_pool1d(padded, kernel_size=window, stride=1).squeeze(1)

    def _seasonal_mean(self, detrended, period):
        bsz, length = detrended.shape
        seasonal = torch.zeros_like(detrended)
        for offset in range(period):
            idx = torch.arange(offset, length, period, device=detrended.device)
            if idx.numel() == 0:
                continue
            mean = detrended[:, idx].mean(dim=1, keepdim=True)
            seasonal[:, idx] = mean
        return seasonal

    def _decompose(self, x):
        trend = self._moving_average(x, min(self.trend_length, x.shape[-1]))
        detrended = x - trend
        seasonal = self._seasonal_mean(detrended, min(self.seasonal_length, x.shape[-1]))
        residual = x - trend - seasonal
        return torch.stack([trend, seasonal, residual], dim=1)

    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        del x_dec, x_mark_dec
        self.last_aux_loss = None
        bsz, _, n_vars = x_enc.shape
        means = x_enc.mean(1, keepdim=True).detach()
        x_norm = x_enc - means
        stdev = torch.sqrt(torch.var(x_norm, dim=1, keepdim=True, unbiased=False) + 1e-5)
        x_norm = x_norm / stdev

        x = rearrange(x_norm, "b l m -> (b m) l")
        x = self._decompose(x)
        x = rearrange(x, "b c l -> b c l", c=3)
        x = self.padding_patch_layer(x)
        x = x.unfold(dimension=-1, size=self.patch_size, step=self.stride)
        x = rearrange(x, "b c n p -> b n (c p)", c=3)
        pre_prompted_embedding = self.in_layer(x.float())
        llm_tokens = self.to_llm(pre_prompted_embedding)
        time_embedding = self._patch_time_embedding(x_mark_enc, bsz, n_vars, llm_tokens.shape[1])
        if time_embedding is not None:
            llm_tokens = llm_tokens + self.mark_scale * time_embedding.to(dtype=llm_tokens.dtype)
        semantic_tokens = self.semantic_query(llm_tokens)
        prompt_out = self.prompt_pool(semantic_tokens, value_embed=llm_tokens)
        prompted_embedding = prompt_out["prompted_embedding"]
        last_embedding = self.gpt2(
            inputs_embeds=prompted_embedding,
            output_attentions=False,
            output_hidden_states=False,
            use_cache=False,
            return_dict=True,
        ).last_hidden_state
        last_embedding = self.from_llm(last_embedding)
        outputs = self.out_layer(last_embedding.reshape(bsz * n_vars * 3, -1))
        outputs = rearrange(outputs, "(b m c) h -> b m c h", b=bsz, m=n_vars, c=3)
        outputs = outputs.sum(dim=2)
        outputs = rearrange(outputs, "b m l -> b l m")
        if self.training and self.sim_coef != 0.0:
            self.last_aux_loss = self.sim_coef * prompt_out["reduce_sim"]
        outputs = outputs * stdev[:, :, :n_vars]
        outputs = outputs + means[:, :, :n_vars]
        return outputs

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        del mask
        return self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)

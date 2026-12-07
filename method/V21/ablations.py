from __future__ import annotations

from math import sqrt
from typing import Dict, Mapping, Type

import torch
from torch import nn
from transformers import GPT2Tokenizer

from . import model as v21_model
from .config import ModelConfig
from .diagnostics import training_representation_snapshot as _v21_representation_snapshot
from .model import PhysicsTokenLLM, SeaClutterV21


ABLATION_FULL_V21 = "full_v21"
ABLATION_NO_LLM = "no_llm"
ABLATION_TIME_LLM_REPROGRAMMING = "time_llm_reprogramming"
ABLATION_TIME_LLM_CONTEXT = "time_llm_context"
ABLATION_VARIANTS = (
    ABLATION_FULL_V21,
    ABLATION_NO_LLM,
    ABLATION_TIME_LLM_REPROGRAMMING,
    ABLATION_TIME_LLM_CONTEXT,
)


class _DirectQueryContract:
    """Keep current V21's four-query concatenation on older server snapshots."""

    def _return_query_states(
        self,
        query_states: torch.Tensor,
        retrieval: Dict[str, torch.Tensor],
    ):
        if hasattr(self, "query_gate"):
            # The old server SeaClutterV21 consumes a three-value contract. Pass
            # the concatenated state as its `shared` value; the weights exist
            # only to keep its diagnostic schema stable and are not decoded.
            diagnostic_weights = query_states.new_full(
                query_states.shape[:2], 1.0 / float(query_states.shape[1])
            )
            return query_states.flatten(start_dim=1), diagnostic_weights, retrieval
        return query_states, retrieval

    def forward(
        self,
        patches: torch.Tensor,
        physics: torch.Tensor,
        metadata: torch.Tensor,
        retrieval_metadata: torch.Tensor | None = None,
        sample_indices: torch.Tensor | None = None,
    ):
        programmed = self.programmed_tokens(patches, physics, metadata)
        if retrieval_metadata is None:
            retrieval_metadata = metadata
        examples, retrieval = self._exemplar_sequence(
            physics, retrieval_metadata, sample_indices, programmed.dtype
        )
        if self.use_llm:
            prompt = self.prompt.to(device=patches.device, dtype=programmed.dtype)
            prompt = prompt.unsqueeze(0).expand(patches.shape[0], -1, -1)
            query_prompt = self.query_prompt.to(device=patches.device, dtype=programmed.dtype)
            query_prompt = query_prompt.unsqueeze(0).expand(patches.shape[0], -1, -1)
            sequence = [prompt]
            if examples is not None:
                sequence.append(examples)
            sequence.extend((query_prompt, programmed))
            self.backbone.eval()
            query_hidden = self.backbone(
                inputs_embeds=torch.cat(sequence, dim=1),
                use_cache=False,
            ).last_hidden_state[:, -self.config.query_count :]
        else:
            sequence = (
                torch.cat((examples, programmed), dim=1)
                if examples is not None
                else programmed
            )
            length = sequence.shape[1]
            mask = torch.full(
                (length, length),
                float("-inf"),
                device=programmed.device,
                dtype=programmed.dtype,
            )
            mask = torch.triu(mask, diagonal=1)
            query_hidden = self.fallback(sequence, mask=mask)[
                :, -self.config.query_count :
            ]
        return self._return_query_states(self.query_projection(query_hidden), retrieval)


class DirectQueryPhysicsTokenLLM(_DirectQueryContract, PhysicsTokenLLM):
    """Unchanged V21 token path with direct, non-pooled four-query decoding."""


class TimeLLMReprogramming(nn.Module):
    """Time-LLM vocabulary-prototype cross-attention reprogramming."""

    def __init__(
        self,
        d_target: int,
        d_llm: int,
        vocab_size: int,
        num_tokens: int = 1000,
        n_heads: int = 8,
        d_keys: int = 32,
        dropout: float = 0.10,
    ) -> None:
        super().__init__()
        if d_keys <= 0 or n_heads <= 0:
            raise ValueError("Time-LLM attention dimensions must be positive")
        self.n_heads = int(n_heads)
        self.d_keys = int(d_keys)
        self.mapping_layer = nn.Linear(int(vocab_size), int(num_tokens))
        self.query_projection = nn.Linear(d_target, self.d_keys * self.n_heads)
        self.key_projection = nn.Linear(d_llm, self.d_keys * self.n_heads)
        self.value_projection = nn.Linear(d_llm, self.d_keys * self.n_heads)
        self.out_projection = nn.Linear(self.d_keys * self.n_heads, d_llm)
        self.dropout = nn.Dropout(dropout)

    @property
    def codes(self) -> nn.Linear:
        """Compatibility view used by V21's read-only representation monitor."""
        return self.query_projection

    def source_prototypes(self, word_embeddings: torch.Tensor) -> torch.Tensor:
        mapping_dtype = self.mapping_layer.weight.dtype
        vocabulary = word_embeddings.detach().to(dtype=mapping_dtype)
        return self.mapping_layer(vocabulary.transpose(0, 1)).transpose(0, 1)

    def coordinate_state(
        self, target: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        projected = self.query_projection(target)
        return target, projected, projected

    def forward(self, target: torch.Tensor, word_embeddings: torch.Tensor) -> torch.Tensor:
        source = self.source_prototypes(word_embeddings)
        batch, length, _ = target.shape
        source_length = source.shape[0]
        query = self.query_projection(target).view(
            batch, length, self.n_heads, self.d_keys
        )
        key = self.key_projection(source).view(source_length, self.n_heads, self.d_keys)
        value = self.value_projection(source).view(source_length, self.n_heads, self.d_keys)
        scores = torch.einsum("blhe,she->bhls", query, key) / sqrt(self.d_keys)
        attention = self.dropout(torch.softmax(scores, dim=-1))
        programmed = torch.einsum("bhls,she->blhe", attention, value)
        return self.out_projection(programmed.reshape(batch, length, -1))


class TimeLLMReprogrammingPhysicsTokenLLM(_DirectQueryContract, PhysicsTokenLLM):
    """V21 with only its numeric-to-language map replaced by Time-LLM's map."""

    def __init__(self, config: ModelConfig) -> None:
        if not config.use_llm:
            raise ValueError("Time-LLM reprogramming requires the frozen GPT-2 backbone")
        super().__init__(config)
        hidden = int(self.backbone.config.n_embd)
        self.reprogramming = TimeLLMReprogramming(
            d_target=config.numeric_token_dim,
            d_llm=hidden,
            vocab_size=int(self.backbone.wte.weight.shape[0]),
            num_tokens=1000,
            n_heads=8,
            d_keys=32,
            dropout=config.dropout,
        )

    def _program(self, tokens: torch.Tensor, family_ids: torch.Tensor) -> torch.Tensor:
        del family_ids
        return self.reprogramming(tokens, self.backbone.wte.weight)


class TimeLLMContextPhysicsTokenLLM(_DirectQueryContract, PhysicsTokenLLM):
    """V21 numeric interface with Time-LLM's per-sample statistical prompt."""

    def __init__(self, config: ModelConfig) -> None:
        if not config.use_llm:
            raise ValueError("Time-LLM context construction requires the frozen GPT-2 backbone")
        if config.use_exemplar_prompt:
            raise ValueError("Time-LLM context ablation replaces, rather than appends to, V21 exemplars")
        super().__init__(config)
        self.tokenizer = GPT2Tokenizer.from_pretrained(config.llm_path, local_files_only=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    @staticmethod
    def prompt_texts(patches: torch.Tensor, pred_len: int) -> list[str]:
        series = patches[..., 0].reshape(patches.shape[0], -1).detach().float()
        minimum = series.min(dim=1).values
        maximum = series.max(dim=1).values
        median = series.median(dim=1).values
        trend = series.diff(dim=1).sum(dim=1)
        spectrum = torch.fft.rfft(series, dim=1)
        correlation = torch.fft.irfft(spectrum * spectrum.conj(), n=series.shape[1], dim=1)
        lags = torch.topk(correlation, k=min(5, correlation.shape[1]), dim=1).indices
        texts = []
        for index in range(series.shape[0]):
            direction = "upward" if float(trend[index]) > 0.0 else "downward"
            lag_values = ", ".join(str(int(value)) for value in lags[index].tolist())
            texts.append(
                "<|start_prompt|>Dataset description: sea-clutter amplitude history derived from I/Q; "
                f"Task description: forecast the next {pred_len} steps given the previous {series.shape[1]} steps; "
                f"Input statistics: minimum {float(minimum[index]):.6f}, maximum {float(maximum[index]):.6f}, "
                f"median {float(median[index]):.6f}, trend {direction}, top 5 lags {lag_values}"
                "<|end_prompt|>"
            )
        return texts

    def forward(
        self,
        patches: torch.Tensor,
        physics: torch.Tensor,
        metadata: torch.Tensor,
        retrieval_metadata: torch.Tensor | None = None,
        sample_indices: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        del retrieval_metadata, sample_indices
        programmed = self.programmed_tokens(patches, physics, metadata)
        prompt_text = self.prompt_texts(patches, self.config.pred_len)
        encoded = self.tokenizer(
            prompt_text,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.config.llm_prompt_max_tokens,
        )
        input_ids = encoded["input_ids"].to(programmed.device)
        prompt = self.backbone.wte(input_ids).to(dtype=programmed.dtype)
        prompt_mask = encoded["attention_mask"].to(programmed.device)
        token_mask = torch.ones(
            programmed.shape[:2], device=programmed.device, dtype=prompt_mask.dtype
        )
        self.backbone.eval()
        hidden = self.backbone(
            inputs_embeds=torch.cat((prompt, programmed), dim=1),
            attention_mask=torch.cat((prompt_mask, token_mask), dim=1),
            use_cache=False,
        ).last_hidden_state[:, -self.config.query_count :]
        query_states = self.query_projection(hidden)
        zero = programmed.new_zeros(())
        retrieval = {
            "exemplar_retrieval_distance_mean": zero,
            "exemplar_retrieval_distance_max": zero,
            "exemplar_prompt_active": zero,
        }
        return self._return_query_states(query_states, retrieval)


class _PhysicsTokenVariantSeaClutterV21(SeaClutterV21):
    physics_token_class: Type[PhysicsTokenLLM]

    def __init__(self, *args, **kwargs) -> None:
        original = v21_model.PhysicsTokenLLM
        v21_model.PhysicsTokenLLM = self.physics_token_class
        try:
            super().__init__(*args, **kwargs)
        finally:
            v21_model.PhysicsTokenLLM = original
        expected = self.config.query_count * self.config.d_model
        if self.forecast_head.in_features != expected:
            # Older server V21 snapshots used Linear(160, 6) after gated query
            # pooling. The ablation protocol always uses the current direct
            # Linear(640, 6) decoder, without modifying the installed model.py.
            self.forecast_head = nn.Linear(expected, self.config.forecast_basis_dim)
            nn.init.zeros_(self.forecast_head.weight)
            nn.init.zeros_(self.forecast_head.bias)


class DirectQuerySeaClutterV21(_PhysicsTokenVariantSeaClutterV21):
    physics_token_class = DirectQueryPhysicsTokenLLM


class TimeLLMReprogrammingSeaClutterV21(_PhysicsTokenVariantSeaClutterV21):
    physics_token_class = TimeLLMReprogrammingPhysicsTokenLLM


class TimeLLMContextSeaClutterV21(_PhysicsTokenVariantSeaClutterV21):
    physics_token_class = TimeLLMContextPhysicsTokenLLM


def model_class_for_ablation(variant: str) -> Type[SeaClutterV21]:
    classes: Mapping[str, Type[SeaClutterV21]] = {
        ABLATION_FULL_V21: DirectQuerySeaClutterV21,
        ABLATION_NO_LLM: DirectQuerySeaClutterV21,
        ABLATION_TIME_LLM_REPROGRAMMING: TimeLLMReprogrammingSeaClutterV21,
        ABLATION_TIME_LLM_CONTEXT: TimeLLMContextSeaClutterV21,
    }
    try:
        return classes[variant]
    except KeyError as exc:
        raise ValueError(f"unknown V21 ablation: {variant!r}") from exc


def ablation_representation_snapshot(
    variant: str,
    model: nn.Module,
    batch: Mapping[str, torch.Tensor],
    epoch: int,
) -> Dict[str, object]:
    report = _v21_representation_snapshot(model, batch, epoch)
    if variant == ABLATION_TIME_LLM_REPROGRAMMING:
        coefficients = report.get("reprogramming_coefficients")
        if isinstance(coefficients, dict):
            coefficients["mapping"] = (
                "Time-LLM learned 1000-token vocabulary prototypes with 8-head cross-attention"
            )
        report.pop("fixed_geometry", None)
    coefficient = report.get("forecast_coefficients", {})
    programmed = report.get("programmed_tokens", {})
    report["collapse_audit"] = {
        "decoder": "four role-specific query states concatenated into Linear(640, 6)",
        "coefficient_norm_std": coefficient.get("norm_std"),
        "coefficient_off_diagonal_cosine": coefficient.get("off_diagonal_cosine"),
        "programmed_effective_rank": programmed.get("effective_rank"),
        "collapsed_on_monitor_batch": bool(
            float(coefficient.get("norm_std", 0.0)) <= 1e-6
            and float(coefficient.get("off_diagonal_cosine", 1.0)) >= 0.9999
        ),
        "selection_role": "diagnostic only; never used for checkpoint selection",
    }
    return report

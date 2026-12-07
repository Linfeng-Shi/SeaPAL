from math import sqrt
from pathlib import Path

import torch
import torch.nn as nn

from transformers import LlamaConfig, LlamaModel, LlamaTokenizer, GPT2Config, GPT2Model, GPT2Tokenizer, BertConfig, \
    BertModel, BertTokenizer, AutoConfig
from layers.Embed import PatchEmbedding
import transformers
from layers.StandardNorm import Normalize
from transformers import AutoTokenizer, AutoModelForCausalLM

from models.radar_task_prompting import compact_task_prompt

transformers.logging.set_verbosity_error()


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LLM_PATHS = {
    'LLAMA4bit': PROJECT_ROOT / 'hf' / 'llmama1b4bit',
    'LLAMA': PROJECT_ROOT / 'hf' / 'llama7b',
    'LLAMA_CONFIG': PROJECT_ROOT / 'hf' / 'llama7b_4bit',
    'GPT2': PROJECT_ROOT / 'hf' / 'gpt2',
    'BERT': PROJECT_ROOT / 'hf' / 'bert',
    'MiniMind': PROJECT_ROOT / 'hf' / 'minimind3',
}


class FlattenHead(nn.Module):
    def __init__(self, n_vars, nf, target_window, head_dropout=0):
        super().__init__()
        self.n_vars = n_vars
        self.flatten = nn.Flatten(start_dim=-2)
        self.linear = nn.Linear(nf, target_window)
        self.dropout = nn.Dropout(head_dropout)

    def forward(self, x, target_history=None):
        x = self.flatten(x)
        x = self.linear(x)
        x = self.dropout(x)
        return x


def _valid_num_heads(d_model, requested_heads):
    requested_heads = max(1, int(requested_heads))
    heads = min(requested_heads, max(1, int(d_model)))
    while heads > 1 and int(d_model) % heads != 0:
        heads -= 1
    return heads


class TemporalConvHead(nn.Module):
    def __init__(self, n_vars, d_ff, patch_nums, target_window, head_dropout=0):
        super().__init__()
        self.n_vars = n_vars
        self.temporal = nn.Sequential(
            nn.Conv1d(d_ff, d_ff, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Dropout(head_dropout),
            nn.Conv1d(d_ff, d_ff, kernel_size=1),
        )
        self.norm = nn.LayerNorm(d_ff)
        self.flatten = nn.Flatten(start_dim=-2)
        self.linear = nn.Linear(d_ff * patch_nums, target_window)
        self.dropout = nn.Dropout(head_dropout)

    def forward(self, x, target_history=None):
        B, N, D, P = x.shape
        y = x.reshape(B * N, D, P)
        y = self.temporal(y) + y
        y = self.norm(y.transpose(1, 2)).transpose(1, 2)
        y = y.reshape(B, N, D, P)
        y = self.flatten(y)
        y = self.linear(y)
        return self.dropout(y)


class QueryAttentionHead(nn.Module):
    def __init__(self, n_vars, d_ff, patch_nums, target_window, n_heads=8, head_dropout=0):
        super().__init__()
        del patch_nums
        self.n_vars = n_vars
        self.pred_queries = nn.Parameter(torch.zeros(1, target_window, d_ff))
        heads = _valid_num_heads(d_ff, n_heads)
        self.cross_attention = nn.MultiheadAttention(
            d_ff,
            heads,
            dropout=head_dropout,
            batch_first=True,
        )
        self.norm = nn.LayerNorm(d_ff)
        self.value_projection = nn.Linear(d_ff, 1)
        self.dropout = nn.Dropout(head_dropout)
        nn.init.normal_(self.pred_queries, mean=0.0, std=0.02)

    def forward(self, x, target_history=None):
        B, N, D, P = x.shape
        memory = x.permute(0, 1, 3, 2).contiguous().reshape(B * N, P, D)
        query = self.pred_queries.expand(B * N, -1, -1)
        attended, _ = self.cross_attention(query=query, key=memory, value=memory)
        attended = self.norm(attended + query)
        values = self.value_projection(self.dropout(attended)).squeeze(-1)
        return values.reshape(B, N, -1)


class ResidualLinearHead(nn.Module):
    def __init__(self, n_vars, d_ff, patch_nums, target_window, seq_len, head_dropout=0):
        super().__init__()
        self.hidden_head = FlattenHead(n_vars, d_ff * patch_nums, target_window, head_dropout)
        self.history_projection = nn.Linear(seq_len, target_window)
        self.gate_logit = nn.Parameter(torch.tensor(-2.0))

    def forward(self, x, target_history=None):
        hidden_forecast = self.hidden_head(x)
        if target_history is None:
            return hidden_forecast
        history = target_history.float()
        if history.size(-1) != self.history_projection.in_features:
            history = torch.nn.functional.interpolate(
                history,
                size=self.history_projection.in_features,
                mode='linear',
                align_corners=False
            )
        residual = self.history_projection(history)
        return hidden_forecast + torch.sigmoid(self.gate_logit) * residual


class SpectralBasisHead(nn.Module):
    def __init__(self, n_vars, d_ff, patch_nums, target_window, num_frequencies=16, head_dropout=0):
        super().__init__()
        del patch_nums
        self.n_vars = n_vars
        self.target_window = int(target_window)
        self.num_frequencies = max(1, min(int(num_frequencies), max(1, int(target_window) // 2)))
        basis = self._build_basis(self.target_window, self.num_frequencies)
        self.register_buffer('basis', basis, persistent=False)
        self.norm = nn.LayerNorm(d_ff)
        self.coefficients = nn.Sequential(
            nn.Linear(d_ff, d_ff),
            nn.GELU(),
            nn.Dropout(head_dropout),
            nn.Linear(d_ff, basis.shape[0]),
        )

    @staticmethod
    def _build_basis(target_window, num_frequencies):
        steps = torch.linspace(0.0, 1.0, int(target_window))
        basis = [torch.ones_like(steps), 2.0 * steps - 1.0]
        for freq in range(1, int(num_frequencies) + 1):
            angle = 2.0 * torch.pi * float(freq) * steps
            basis.append(torch.sin(angle))
            basis.append(torch.cos(angle))
        return torch.stack(basis, dim=0)

    def forward(self, x, target_history=None):
        pooled = self.norm(x.mean(dim=-1))
        coefficients = self.coefficients(pooled)
        return torch.matmul(coefficients, self.basis)


def build_output_head(configs, n_vars, d_ff, patch_nums, head_nf, pred_len):
    head_name = str(getattr(configs, 'llm_output_head', 'flatten') or 'flatten').strip().lower()
    head_dropout = getattr(configs, 'head_dropout', getattr(configs, 'dropout', 0.0))
    if head_name in {'flatten', 'linear'}:
        return FlattenHead(n_vars, head_nf, pred_len, head_dropout=head_dropout)
    if head_name in {'temporal_conv', 'conv', 'tcn'}:
        return TemporalConvHead(n_vars, d_ff, patch_nums, pred_len, head_dropout=head_dropout)
    if head_name in {'query_attn', 'query_attention', 'cross_attn', 'cross_attention'}:
        return QueryAttentionHead(
            n_vars,
            d_ff,
            patch_nums,
            pred_len,
            n_heads=getattr(configs, 'n_heads', 8),
            head_dropout=head_dropout,
        )
    if head_name in {'residual_linear', 'linear_residual', 'ar_residual'}:
        return ResidualLinearHead(
            n_vars,
            d_ff,
            patch_nums,
            pred_len,
            seq_len=getattr(configs, 'seq_len', 96),
            head_dropout=head_dropout,
        )
    if head_name in {'spectral_basis', 'fourier', 'frequency'}:
        return SpectralBasisHead(
            n_vars,
            d_ff,
            patch_nums,
            pred_len,
            num_frequencies=getattr(configs, 'spectral_basis_frequencies', 16),
            head_dropout=head_dropout,
        )
    raise ValueError(
        f"Unsupported llm_output_head={head_name}. "
        "Choose from flatten, temporal_conv, query_attn, residual_linear, spectral_basis."
    )


class DirectProjectionAdapter(nn.Module):
    uses_source_embeddings = False

    def __init__(self, d_model, d_llm, dropout=0.1):
        super().__init__()
        self.projection = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_llm),
            nn.Dropout(dropout),
        )

    def forward(self, target_embedding):
        return self.projection(target_embedding)


class MLPProjectionAdapter(nn.Module):
    uses_source_embeddings = False

    def __init__(self, d_model, d_llm, hidden_dim, dropout=0.1):
        super().__init__()
        hidden_dim = max(int(hidden_dim), int(d_model))
        self.projection = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, d_llm),
            nn.Dropout(dropout),
        )

    def forward(self, target_embedding):
        return self.projection(target_embedding)


class GatedProjectionAdapter(nn.Module):
    uses_source_embeddings = False

    def __init__(self, d_model, d_llm, hidden_dim, dropout=0.1):
        super().__init__()
        hidden_dim = max(int(hidden_dim), int(d_model))
        self.norm = nn.LayerNorm(d_model)
        self.value = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, d_llm),
        )
        self.gate = nn.Linear(d_model, d_llm)
        self.dropout = nn.Dropout(dropout)

    def forward(self, target_embedding):
        x = self.norm(target_embedding)
        return self.dropout(self.value(x) * torch.sigmoid(self.gate(x)))


class TemporalConvProjectionAdapter(nn.Module):
    uses_source_embeddings = False

    def __init__(self, d_model, d_llm, dropout=0.1):
        super().__init__()
        self.input_projection = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_llm),
        )
        self.temporal = nn.Sequential(
            nn.Conv1d(d_llm, d_llm, kernel_size=3, padding=1, groups=d_llm),
            nn.GELU(),
            nn.Conv1d(d_llm, d_llm, kernel_size=1),
        )
        self.norm = nn.LayerNorm(d_llm)
        self.dropout = nn.Dropout(dropout)

    def forward(self, target_embedding):
        x = self.input_projection(target_embedding)
        y = self.temporal(x.transpose(1, 2)).transpose(1, 2)
        return self.dropout(self.norm(x + y))


def build_llm_adapter(configs, d_model, n_heads, d_ff, d_llm):
    adapter_name = str(getattr(configs, 'llm_adapter', 'reprogramming') or 'reprogramming').strip().lower()
    dropout = getattr(configs, 'adapter_dropout', getattr(configs, 'dropout', 0.1))
    hidden_dim = getattr(configs, 'adapter_hidden_dim', d_ff)
    if adapter_name in {'reprogramming', 'feature_reprogramming', 'word_reprogramming'}:
        return ReprogrammingLayer(d_model, n_heads, d_ff, d_llm)
    if adapter_name in {'direct', 'linear', 'direct_linear'}:
        return DirectProjectionAdapter(d_model, d_llm, dropout=dropout)
    if adapter_name in {'mlp', 'projector_mlp'}:
        return MLPProjectionAdapter(d_model, d_llm, hidden_dim=hidden_dim, dropout=dropout)
    if adapter_name in {'gated', 'gated_mlp', 'gated_projector'}:
        return GatedProjectionAdapter(d_model, d_llm, hidden_dim=hidden_dim, dropout=dropout)
    if adapter_name in {'temporal_conv', 'conv_projector', 'temporal_conv_projector'}:
        return TemporalConvProjectionAdapter(d_model, d_llm, dropout=dropout)
    raise ValueError(
        f"Unsupported llm_adapter={adapter_name}. "
        "Choose from reprogramming, direct_linear, mlp, gated_mlp, temporal_conv."
    )


class Model(nn.Module):

    @staticmethod
    def _resolve_model_path(path_or_name, default_path_or_name):
        path_or_name = str(path_or_name or default_path_or_name)
        path = Path(path_or_name)
        if path.is_absolute():
            return str(path)
        repo_path = PROJECT_ROOT / path
        if repo_path.exists():
            return str(repo_path)
        return path_or_name

    def __init__(self, configs, patch_len=16, stride=8):
        super(Model, self).__init__()
        self.task_name = configs.task_name
        self.pred_len = configs.pred_len
        self.seq_len = configs.seq_len
        self.radar_task_name = str(getattr(configs, "radar_task_name", "") or "radar amplitude forecasting")
        self.radar_task_prompt = str(getattr(configs, "radar_task_prompt", "") or "")
        self.radar_task_split_unit = str(getattr(configs, "radar_task_split_unit", "") or "")
        self.radar_task_generalization = str(getattr(configs, "radar_task_generalization", "") or "")
        self.radar_task_objective_prompt = compact_task_prompt(
            self.radar_task_name,
            self.radar_task_split_unit,
            self.radar_task_generalization,
            self.radar_task_prompt,
            include_context=True,
            max_context_chars=160,
        )
        self.d_ff = configs.d_ff
        self.top_k = 5
        self.d_llm = configs.llm_dim
        self.patch_len = configs.patch_len
        self.stride = configs.stride
        self.llm_model_path = getattr(configs, 'llm_model_path', '')
        self.minimind_model_path = getattr(configs, 'minimind_model_path', 'samz/minimind-pretrain')
        self.llm_requires_hidden_states = configs.llm_model == 'MiniMind'

        if configs.llm_model == 'LLAMA4bit':
            llm_path = self._resolve_model_path(self.llm_model_path, DEFAULT_LLM_PATHS['LLAMA4bit'])
            # self.llama_config = LlamaConfig.from_pretrained('/mnt/alps/modelhub/pretrained_model/LLaMA/7B_hf/')
            self.llama_config = LlamaConfig.from_pretrained(llm_path)
            self.llama_config.num_hidden_layers = configs.llm_layers
            self.llama_config.output_attentions = False
            self.llama_config.output_hidden_states = False
            self.llama_config.use_cache = False
            try:
                self.llm_model = LlamaModel.from_pretrained(
                    # "/mnt/alps/modelhub/pretrained_model/LLaMA/7B_hf/",
                    llm_path,
                    trust_remote_code=True,
                    config=self.llama_config,
                )
            except Exception as e:  # downloads model from HF is not already done
                print("Local model files not found. Attempting to download...", e)
                self.llm_model = LlamaModel.from_pretrained(
                    # "/mnt/alps/modelhub/pretrained_model/LLaMA/7B_hf/",
                    llm_path,
                    trust_remote_code=True,
                    config=self.llama_config,
                )
            try:
                self.tokenizer = AutoTokenizer.from_pretrained(llm_path, trust_remote_code=True)
            except Exception as e:  # downloads the tokenizer from HF if not already done
                print("Local tokenizer files not found. Atempting to download them..", e)
                self.tokenizer = AutoTokenizer.from_pretrained(llm_path, trust_remote_code=True)
        elif configs.llm_model == 'LLAMA':
            llm_path = self._resolve_model_path(self.llm_model_path, DEFAULT_LLM_PATHS['LLAMA'])
            llm_config_path = (
                self._resolve_model_path(self.llm_model_path, DEFAULT_LLM_PATHS['LLAMA_CONFIG'])
                if self.llm_model_path
                else str(DEFAULT_LLM_PATHS['LLAMA_CONFIG'])
            )
            # self.llama_config = LlamaConfig.from_pretrained('/mnt/alps/modelhub/pretrained_model/LLaMA/7B_hf/')
            self.llama_config = LlamaConfig.from_pretrained(llm_config_path)
            self.llama_config.num_hidden_layers = configs.llm_layers
            self.llama_config.output_attentions = False
            self.llama_config.output_hidden_states = False
            self.llama_config.use_cache = False
            try:
                self.llm_model = LlamaModel.from_pretrained(
                    # "/mnt/alps/modelhub/pretrained_model/LLaMA/7B_hf/",
                    llm_path,
                    trust_remote_code=True,
                    local_files_only=True,
                    config=self.llama_config,
                    # load_in_4bit=True
                )
            except Exception as e:  # downloads model from HF is not already done
                print("Local model files not found. Attempting to download...",e)
                self.llm_model = LlamaModel.from_pretrained(
                    # "/mnt/alps/modelhub/pretrained_model/LLaMA/7B_hf/",
                    llm_path,
                    trust_remote_code=True,
                    local_files_only=False,
                    config=self.llama_config,
                    # load_in_4bit=True
                )
            try:
                self.tokenizer = LlamaTokenizer.from_pretrained(
                    # "/mnt/alps/modelhub/pretrained_model/LLaMA/7B_hf/tokenizer.model",
                    llm_path,
                    trust_remote_code=True,
                    local_files_only=True
                )
            except Exception as e:  # downloads the tokenizer from HF if not already done
                print("Local tokenizer files not found. Atempting to download them..",e)
                self.tokenizer = LlamaTokenizer.from_pretrained(
                    # "/mnt/alps/modelhub/pretrained_model/LLaMA/7B_hf/tokenizer.model",
                    llm_path,
                    trust_remote_code=True,
                    local_files_only=False
                )
            # sys.exit()
        elif configs.llm_model == 'GPT2':
            llm_path = self._resolve_model_path(self.llm_model_path, DEFAULT_LLM_PATHS['GPT2'])
            self.gpt2_config = GPT2Config.from_pretrained(llm_path)

            self.gpt2_config.output_attentions = False
            self.gpt2_config.output_hidden_states = False
            self.gpt2_config.use_cache = False
            try:
               self.llm_model = GPT2Model.from_pretrained(
                    llm_path,
                    trust_remote_code=True,
                    local_files_only=True,
                    config=self.gpt2_config,
                )
            except EnvironmentError:  # downloads model from HF is not already done
                print("Local model files not found. Attempting to download...")
                self.llm_model = GPT2Model.from_pretrained(
                    llm_path,
                    trust_remote_code=True,
                    local_files_only=False,
                    config=self.gpt2_config,
                )

            try:
                self.tokenizer = GPT2Tokenizer.from_pretrained(
                    llm_path,
                    trust_remote_code=True,
                    local_files_only=True
                )
            except EnvironmentError:  # downloads the tokenizer from HF if not already done
                print("Local tokenizer files not found. Atempting to download them..")
                self.tokenizer = GPT2Tokenizer.from_pretrained(
                    llm_path,
                    trust_remote_code=True,
                    local_files_only=False
                )
        elif configs.llm_model == 'BERT':
            llm_path = self._resolve_model_path(self.llm_model_path, DEFAULT_LLM_PATHS['BERT'])
            self.bert_config = BertConfig.from_pretrained(llm_path)

            self.bert_config.num_hidden_layers = configs.llm_layers
            self.bert_config.output_attentions = False
            self.bert_config.output_hidden_states = False
            try:
                self.llm_model = BertModel.from_pretrained(
                    llm_path,
                    trust_remote_code=True,
                    local_files_only=True,
                    config=self.bert_config,
                )
            except EnvironmentError:  # downloads model from HF is not already done
                print("Local model files not found. Attempting to download...")
                self.llm_model = BertModel.from_pretrained(
                    llm_path,
                    trust_remote_code=True,
                    local_files_only=False,
                    config=self.bert_config,
                )

            try:
                self.tokenizer = BertTokenizer.from_pretrained(
                    llm_path,
                    trust_remote_code=True,
                    local_files_only=True
                )
            except EnvironmentError:  # downloads the tokenizer from HF if not already done
                print("Local tokenizer files not found. Atempting to download them..")
                self.tokenizer = BertTokenizer.from_pretrained(
                    llm_path,
                    trust_remote_code=True,
                    local_files_only=False
                )
        elif configs.llm_model == 'MiniMind':
            llm_path = self._resolve_model_path(
                self.llm_model_path or self.minimind_model_path,
                DEFAULT_LLM_PATHS['MiniMind']
            )
            # MiniMind branch: load through HF auto classes for compatibility with
            # repository-defined custom architectures/tokenizers.
            try:
                self.minimind_config = AutoConfig.from_pretrained(
                    llm_path,
                    trust_remote_code=True,
                    local_files_only=True
                )
            except Exception as e:
                print("Local MiniMind config files not found. Attempting to download...", e)
                self.minimind_config = AutoConfig.from_pretrained(
                    llm_path,
                    trust_remote_code=True,
                    local_files_only=False
                )
            self.minimind_config.output_attentions = True
            self.minimind_config.output_hidden_states = True
            if hasattr(self.minimind_config, 'use_cache'):
                self.minimind_config.use_cache = False
            if hasattr(self.minimind_config, 'num_hidden_layers'):
                self.minimind_config.num_hidden_layers = configs.llm_layers
            try:
                self.llm_model = AutoModelForCausalLM.from_pretrained(
                    llm_path,
                    trust_remote_code=True,
                    local_files_only=True,
                    config=self.minimind_config,
                )
            except Exception as e:
                print("Local MiniMind model files not found. Attempting to download...", e)
                self.llm_model = AutoModelForCausalLM.from_pretrained(
                    llm_path,
                    trust_remote_code=True,
                    local_files_only=False,
                    config=self.minimind_config,
                )
            try:
                self.tokenizer = AutoTokenizer.from_pretrained(
                    llm_path,
                    trust_remote_code=True,
                    local_files_only=True
                )
            except Exception as e:
                print("Local MiniMind tokenizer files not found. Attempting to download...", e)
                self.tokenizer = AutoTokenizer.from_pretrained(
                    llm_path,
                    trust_remote_code=True,
                    local_files_only=False
                )
        else:
            raise Exception('LLM model is not defined')

        if self.tokenizer.eos_token:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        else:
            pad_token = '[PAD]'
            self.tokenizer.add_special_tokens({'pad_token': pad_token})
            self.tokenizer.pad_token = pad_token

        # Keep d_llm aligned with the loaded backbone embedding dimension so new
        # backbones (e.g., MiniMind variants) do not require manual llm_dim edits.
        actual_d_llm = self.llm_model.get_input_embeddings().weight.shape[1]
        if self.d_llm != actual_d_llm:
            print(f"[TimeLLM] llm_dim={self.d_llm} mismatches backbone dim={actual_d_llm}; auto-adjusting llm_dim.")
            self.d_llm = actual_d_llm

        for param in self.llm_model.parameters():
            param.requires_grad = False

        if configs.prompt_domain:
            self.description = configs.content
        else:
            self.description = 'This model performs time-series forecasting from historical observations.'

        self.dropout = nn.Dropout(configs.dropout)

        self.patch_embedding = PatchEmbedding(
            configs.d_model, self.patch_len, self.stride, configs.dropout)

        self.word_embeddings = self.llm_model.get_input_embeddings().weight
        self.vocab_size = self.word_embeddings.shape[0]
        self.num_tokens = 1000
        self.mapping_layer = nn.Linear(self.vocab_size, self.num_tokens)

        self.reprogramming_layer = build_llm_adapter(
            configs,
            configs.d_model,
            configs.n_heads,
            self.d_ff,
            self.d_llm,
        )
        self.adapter_uses_source_embeddings = bool(
            getattr(self.reprogramming_layer, 'uses_source_embeddings', False)
        )
        if not self.adapter_uses_source_embeddings:
            for param in self.mapping_layer.parameters():
                param.requires_grad = False

        self.patch_nums = int((configs.seq_len - self.patch_len) / self.stride + 2)
        self.head_nf = self.d_ff * self.patch_nums

        if self.task_name == 'long_term_forecast' or self.task_name == 'short_term_forecast':
            self.output_projection = build_output_head(
                configs,
                configs.enc_in,
                self.d_ff,
                self.patch_nums,
                self.head_nf,
                self.pred_len,
            )
        else:
            raise NotImplementedError

        self.normalize_layers = Normalize(configs.enc_in, affine=False)

    def _get_source_embeddings(self):
        mapping_dtype = self.mapping_layer.weight.dtype
        return self.mapping_layer(
            self.word_embeddings.to(dtype=mapping_dtype).permute(1, 0)
        ).permute(1, 0)

    def _adapt_patch_embeddings(self, patch_embeddings):
        if self.adapter_uses_source_embeddings:
            source_embeddings = self._get_source_embeddings()
            return self.reprogramming_layer(patch_embeddings, source_embeddings, source_embeddings)
        return self.reprogramming_layer(patch_embeddings)

    def _project_forecast(self, hidden_patches, target_history=None):
        hidden_patches = hidden_patches[:, :, :, -self.patch_nums:]
        return self.output_projection(hidden_patches, target_history=target_history)

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        if self.task_name == 'long_term_forecast' or self.task_name == 'short_term_forecast':
            dec_out = self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)
            return dec_out[:, -self.pred_len:, :]
        return None

    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        x_enc = self.normalize_layers(x_enc, 'norm')

        B, T, N = x_enc.size()
        x_enc = x_enc.permute(0, 2, 1).contiguous().reshape(B * N, T, 1)

        min_values = torch.min(x_enc, dim=1)[0]
        max_values = torch.max(x_enc, dim=1)[0]
        medians = torch.median(x_enc, dim=1).values
        lags = self.calcute_lags(x_enc)
        trends = x_enc.diff(dim=1).sum(dim=1)

        prompt_txt = []
        for b in range(x_enc.shape[0]):
            min_values_str = str(min_values[b].tolist()[0])
            max_values_str = str(max_values[b].tolist()[0])
            median_values_str = str(medians[b].tolist()[0])
            lags_values_str = str(lags[b].tolist())
            prompt_ = (
                f"<|start_prompt|>Dataset description: {self.description}"
                f"Task description: forecast the next {str(self.pred_len)} steps given the previous {str(self.seq_len)} steps information; "
                f"Radar task setting: {self.radar_task_objective_prompt}; "
                "Input statistics: "
                f"min value {min_values_str}, "
                f"max value {max_values_str}, "
                f"median value {median_values_str}, "
                f"the trend of input is {'upward' if trends[b] > 0 else 'downward'}, "
                f"top 5 lags are : {lags_values_str}<|<end_prompt>|>"
            )

            prompt_txt.append(prompt_)

        x_enc = x_enc.reshape(B, N, T).permute(0, 2, 1).contiguous()
        prompt = self.tokenizer(prompt_txt, return_tensors="pt", padding=True, truncation=True, max_length=2048).input_ids
        prompt_embeddings = self.llm_model.get_input_embeddings()(prompt.to(x_enc.device))  # (batch, prompt_token, dim)

        x_enc = x_enc.permute(0, 2, 1).contiguous()
        target_history = x_enc
        patch_dtype = self.patch_embedding.value_embedding.tokenConv.weight.dtype
        enc_out, n_vars = self.patch_embedding(x_enc.to(dtype=patch_dtype))
        enc_out = self._adapt_patch_embeddings(enc_out)
        llama_enc_out = torch.cat([prompt_embeddings, enc_out], dim=1)
        dec_out = self._forward_llm_last_hidden(llama_enc_out)
        dec_out = dec_out[:, :, :self.d_ff]

        dec_out = torch.reshape(
            dec_out, (-1, n_vars, dec_out.shape[-2], dec_out.shape[-1]))
        dec_out = dec_out.permute(0, 1, 3, 2).contiguous()

        dec_out = self._project_forecast(dec_out, target_history=target_history)
        dec_out = dec_out.permute(0, 2, 1).contiguous()

        dec_out = self.normalize_layers(dec_out, 'denorm')

        return dec_out

    def _forward_llm_last_hidden(self, input_embeds):
        """
        Unified hidden-state extraction for different HF model families.
        BaseModel outputs usually expose `last_hidden_state`; CausalLM outputs
        may expose only `hidden_states`, depending on implementation.
        """
        forward_kwargs = {
            'inputs_embeds': input_embeds,
            'output_attentions': False,
            'output_hidden_states': bool(self.llm_requires_hidden_states),
            'return_dict': True,
        }
        if hasattr(getattr(self.llm_model, 'config', None), 'use_cache'):
            forward_kwargs['use_cache'] = False
        try:
            outputs = self.llm_model(**forward_kwargs)
        except TypeError:
            forward_kwargs.pop('use_cache', None)
            outputs = self.llm_model(**forward_kwargs)
        if hasattr(outputs, 'last_hidden_state') and outputs.last_hidden_state is not None:
            return outputs.last_hidden_state
        if hasattr(outputs, 'hidden_states') and outputs.hidden_states is not None and len(outputs.hidden_states) > 0:
            return outputs.hidden_states[-1]
        if hasattr(outputs, 'logits'):
            raise RuntimeError(
                "LLM output does not expose hidden states. Please ensure output_hidden_states=True "
                "for the selected backbone."
            )
        if isinstance(outputs, tuple) and len(outputs) > 0:
            candidate = outputs[0]
            if hasattr(candidate, 'shape') and len(candidate.shape) == 3 and candidate.shape[-1] == self.d_llm:
                return candidate
        raise RuntimeError("Unable to extract hidden states from llm_model outputs.")

    def calcute_lags(self, x_enc):
        q_fft = torch.fft.rfft(x_enc.permute(0, 2, 1).contiguous(), dim=-1)
        k_fft = torch.fft.rfft(x_enc.permute(0, 2, 1).contiguous(), dim=-1)
        res = q_fft * torch.conj(k_fft)
        corr = torch.fft.irfft(res, dim=-1)
        mean_value = torch.mean(corr, dim=1)
        _, lags = torch.topk(mean_value, self.top_k, dim=-1)
        return lags


class ReprogrammingLayer(nn.Module):
    uses_source_embeddings = True

    def __init__(self, d_model, n_heads, d_keys=None, d_llm=None, attention_dropout=0.1):
        super(ReprogrammingLayer, self).__init__()

        d_keys = d_keys or (d_model // n_heads)

        self.query_projection = nn.Linear(d_model, d_keys * n_heads)
        self.key_projection = nn.Linear(d_llm, d_keys * n_heads)
        self.value_projection = nn.Linear(d_llm, d_keys * n_heads)
        self.out_projection = nn.Linear(d_keys * n_heads, d_llm)
        self.n_heads = n_heads
        self.dropout = nn.Dropout(attention_dropout)

    def forward(self, target_embedding, source_embedding, value_embedding):
        B, L, _ = target_embedding.shape
        S, _ = source_embedding.shape
        H = self.n_heads

        target_embedding = self.query_projection(target_embedding).view(B, L, H, -1)
        source_embedding = self.key_projection(source_embedding).view(S, H, -1)
        value_embedding = self.value_projection(value_embedding).view(S, H, -1)

        out = self.reprogramming(target_embedding, source_embedding, value_embedding)

        out = out.reshape(B, L, -1)

        return self.out_projection(out)

    def reprogramming(self, target_embedding, source_embedding, value_embedding):
        B, L, H, E = target_embedding.shape

        scale = 1. / sqrt(E)

        scores = torch.einsum("blhe,she->bhls", target_embedding, source_embedding)

        A = self.dropout(torch.softmax(scale * scores, dim=-1))
        reprogramming_embedding = torch.einsum("bhls,she->blhe", A, value_embedding)

        return reprogramming_embedding

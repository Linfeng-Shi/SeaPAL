import torch
import torch.nn as nn


def _as_bool(value, default=False):
    if value is None:
        return bool(default)
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() not in {"0", "false", "no", "off", ""}


def _parse_output_indices(configs, enc_in, c_out):
    raw = getattr(configs, "output_indices", None)
    if raw is None or str(raw).strip() == "":
        if int(c_out) == int(enc_in):
            return list(range(int(c_out)))
        target_idx = int(getattr(configs, "target_idx", 0))
        if target_idx < 0:
            target_idx = int(enc_in) + target_idx
        target_idx = min(max(target_idx, 0), int(enc_in) - 1)
        return [target_idx]

    items = raw if isinstance(raw, (list, tuple)) else str(raw).replace(";", ",").split(",")
    indices = []
    for item in items:
        text = str(item).strip()
        if not text:
            continue
        idx = int(text)
        if idx < 0:
            idx = int(enc_in) + idx
        if 0 <= idx < int(enc_in) and idx not in indices:
            indices.append(idx)

    if not indices:
        return _parse_output_indices(type("Cfg", (), {"target_idx": 0})(), enc_in, c_out)
    return indices[: int(c_out)]


class AdditiveAttention(nn.Module):
    def __init__(self, encoder_size, decoder_size, attention_size):
        super().__init__()
        self.encoder_projection = nn.Linear(encoder_size, attention_size, bias=False)
        self.decoder_projection = nn.Linear(decoder_size, attention_size, bias=False)
        self.score_projection = nn.Linear(attention_size, 1, bias=False)

    def forward(self, encoder_outputs, decoder_outputs):
        # encoder_outputs: [B, S, E], decoder_outputs: [B, P, H]
        enc = self.encoder_projection(encoder_outputs).unsqueeze(1)
        dec = self.decoder_projection(decoder_outputs).unsqueeze(2)
        scores = self.score_projection(torch.tanh(enc + dec)).squeeze(-1)
        weights = torch.softmax(scores, dim=-1)
        return torch.bmm(weights, encoder_outputs)


class Model(nn.Module):
    """
    Attention-based LSTM encoder-decoder baseline for time-series forecasting.

    The previous baseline compressed the whole input window into the final LSTM
    state and regressed the full horizon with one MLP. That often collapses to a
    smooth conditional mean on noisy long-horizon sea-clutter data. This version
    keeps all encoder states, decodes every horizon step with an LSTM decoder,
    attends over the history, and predicts residual changes from the last known
    target value.
    """

    def __init__(self, configs):
        super(Model, self).__init__()
        self.task_name = configs.task_name
        self.seq_len = int(configs.seq_len)
        self.label_len = int(getattr(configs, "label_len", self.seq_len))
        self.pred_len = int(configs.pred_len)
        self.enc_in = int(configs.enc_in)
        self.c_out = int(configs.c_out)

        hidden_size = int(configs.d_model)
        num_layers = max(1, int(configs.e_layers))
        recurrent_dropout = float(configs.dropout) if num_layers > 1 else 0.0
        head_size = max(1, int(getattr(configs, "lstm_head_dim", hidden_size)))
        attention_size = max(1, int(getattr(configs, "lstm_attention_dim", hidden_size)))
        self.use_residual = _as_bool(getattr(configs, "lstm_residual", 1), default=True)
        self.bidirectional = _as_bool(getattr(configs, "lstm_bidirectional", 1), default=True)
        self.num_layers = num_layers
        self.hidden_size = hidden_size
        self.num_directions = 2 if self.bidirectional else 1
        self.encoder_size = hidden_size * self.num_directions
        self.output_indices = _parse_output_indices(configs, self.enc_in, self.c_out)

        self.encoder = nn.LSTM(
            input_size=self.enc_in,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=recurrent_dropout,
            bidirectional=self.bidirectional,
        )
        self.value_projection = nn.Linear(self.c_out, hidden_size)
        self.horizon_embedding = nn.Embedding(self.pred_len, hidden_size)
        self.decoder_norm = nn.LayerNorm(hidden_size)
        self.decoder = nn.LSTM(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=recurrent_dropout,
        )
        self.hidden_bridge = nn.Linear(self.encoder_size, hidden_size)
        self.cell_bridge = nn.Linear(self.encoder_size, hidden_size)
        self.attention = AdditiveAttention(self.encoder_size, hidden_size, attention_size)
        self.output_head = nn.Sequential(
            nn.Linear(hidden_size + self.encoder_size, head_size),
            nn.GELU(),
            nn.Dropout(float(configs.dropout)),
            nn.Linear(head_size, self.c_out),
        )

    def _merge_encoder_state(self, state):
        if not self.bidirectional:
            return state

        batch_size = state.shape[1]
        state = state.view(self.num_layers, self.num_directions, batch_size, self.hidden_size)
        state = state.transpose(1, 2).reshape(
            self.num_layers,
            batch_size,
            self.encoder_size,
        )
        return state

    def _decoder_initial_state(self, encoder_state):
        hidden, cell = encoder_state
        hidden = self.hidden_bridge(self._merge_encoder_state(hidden))
        cell = self.cell_bridge(self._merge_encoder_state(cell))
        return hidden.contiguous(), cell.contiguous()

    def _last_known_target(self, x_enc, x_dec=None):
        if (
            x_dec is not None
            and x_dec.ndim == 3
            and x_dec.shape[1] >= max(1, self.label_len)
            and x_dec.shape[-1] == self.c_out
        ):
            return x_dec[:, self.label_len - 1:self.label_len, :]

        if self.c_out == self.enc_in:
            return x_enc[:, -1:, :self.c_out]

        indices = [min(max(idx, 0), self.enc_in - 1) for idx in self.output_indices]
        while len(indices) < self.c_out:
            indices.append(indices[-1])
        return x_enc[:, -1:, indices[:self.c_out]]

    def forecast(self, x_enc, x_dec=None):
        # x_enc: [B, seq_len, enc_in]
        encoder_outputs, encoder_state = self.encoder(x_enc)
        decoder_state = self._decoder_initial_state(encoder_state)

        batch_size = x_enc.size(0)
        last_target = self._last_known_target(x_enc, x_dec)
        horizon_ids = torch.arange(self.pred_len, device=x_enc.device)
        horizon = self.horizon_embedding(horizon_ids).unsqueeze(0).expand(batch_size, -1, -1)
        repeated_value = self.value_projection(last_target).expand(-1, self.pred_len, -1)
        decoder_inputs = self.decoder_norm(repeated_value + horizon)

        decoder_outputs, _ = self.decoder(decoder_inputs, decoder_state)
        context = self.attention(encoder_outputs, decoder_outputs)
        delta = self.output_head(torch.cat([decoder_outputs, context], dim=-1))
        if self.use_residual:
            return last_target + delta
        return delta

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        del x_mark_enc, x_mark_dec, mask
        if self.task_name == 'long_term_forecast' or self.task_name == 'short_term_forecast':
            dec_out = self.forecast(x_enc, x_dec)
            return dec_out[:, -self.pred_len:, :]  # [B, L, D]
        return None

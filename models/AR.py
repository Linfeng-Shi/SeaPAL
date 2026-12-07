import torch
import torch.nn as nn


def _parse_factor_dims(configs):
    raw = getattr(configs, "ar_factor_dims", None)
    if raw is None or str(raw).strip() == "":
        return []
    raw_items = raw if isinstance(raw, (list, tuple)) else str(raw).replace(";", ",").split(",")

    dims = []
    for item in raw_items:
        text = str(item).strip()
        if not text:
            continue
        dim = int(text)
        if dim <= 0:
            continue
        if dim % 32 != 0:
            raise ValueError(f"ar_factor_dims must be multiples of 32, got {dim}.")
        dims.append(dim)
    return dims


def _build_factorized_linear(seq_len, factor_dims, pred_len):
    dims = [seq_len] + list(factor_dims) + [pred_len]
    layers = []
    for i in range(len(dims) - 1):
        layers.append(nn.Linear(dims[i], dims[i + 1]))
    return nn.Sequential(*layers)


class Model(nn.Module):
    """
    Traditional linear autoregressive baseline.
    - Temporal mapping: seq_len -> pred_len via linear regression on lags.
    - Optional channel projection: enc_in -> c_out.
    """

    def __init__(self, configs):
        super(Model, self).__init__()
        self.task_name = configs.task_name
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.enc_in = configs.enc_in
        self.c_out = configs.c_out
        self.factor_dims = _parse_factor_dims(configs)

        # Classical AR-style linear mapping over lag dimension.
        if self.factor_dims:
            self.temporal_linear = _build_factorized_linear(
                self.seq_len,
                self.factor_dims,
                self.pred_len,
            )
        else:
            self.temporal_linear = nn.Linear(self.seq_len, self.pred_len)

        # When output channels differ from input channels, add a channel mapper.
        self.channel_projection = None
        if self.enc_in != self.c_out:
            self.channel_projection = nn.Linear(self.enc_in, self.c_out)

        # Stable initialization similar to linear baselines.
        if not self.factor_dims:
            self.temporal_linear.weight = nn.Parameter(
                (1.0 / self.seq_len) * torch.ones([self.pred_len, self.seq_len])
            )

    def forecast(self, x_enc):
        # x_enc: [B, seq_len, enc_in]
        x = x_enc.permute(0, 2, 1)  # [B, enc_in, seq_len]
        x = self.temporal_linear(x)  # [B, enc_in, pred_len]
        x = x.permute(0, 2, 1)  # [B, pred_len, enc_in]

        if self.channel_projection is not None:
            x = self.channel_projection(x)  # [B, pred_len, c_out]

        return x

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        if self.task_name == 'long_term_forecast' or self.task_name == 'short_term_forecast':
            dec_out = self.forecast(x_enc)
            return dec_out[:, -self.pred_len:, :]  # [B, L, D]
        return None

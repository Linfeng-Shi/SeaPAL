import torch
import torch.nn as nn
import torch.nn.functional as F

from layers.Embed import DataEmbedding_inverted
from layers.SelfAttention_Family import AttentionLayer, FullAttention
from layers.Transformer_EncDec import Encoder, EncoderLayer


class Model(nn.Module):
    """
    iTransformer
    Paper link: https://arxiv.org/abs/2310.06625
    """

    def __init__(self, configs):
        super(Model, self).__init__()
        self.task_name = configs.task_name
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.output_attention = getattr(configs, 'output_attention', False)

        self.enc_embedding = DataEmbedding_inverted(
            configs.seq_len, configs.d_model, configs.embed, configs.freq, configs.dropout
        )
        self.encoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        FullAttention(
                            False,
                            configs.factor,
                            attention_dropout=configs.dropout,
                            output_attention=self.output_attention
                        ),
                        configs.d_model,
                        configs.n_heads
                    ),
                    configs.d_model,
                    configs.d_ff,
                    dropout=configs.dropout,
                    activation=configs.activation
                )
                for _ in range(configs.e_layers)
            ],
            norm_layer=nn.LayerNorm(configs.d_model)
        )

        if self.task_name in {'long_term_forecast', 'short_term_forecast'}:
            self.projection = nn.Linear(configs.d_model, self.pred_len, bias=True)
        elif self.task_name in {'imputation', 'anomaly_detection'}:
            self.projection = nn.Linear(configs.d_model, configs.seq_len, bias=True)
        elif self.task_name == 'classification':
            self.act = F.gelu
            self.dropout = nn.Dropout(configs.dropout)
            self.projection = nn.Linear(configs.d_model * configs.enc_in, configs.num_class)

    def _normalize(self, x):
        means = x.mean(1, keepdim=True).detach()
        x = x - means
        stdev = torch.sqrt(torch.var(x, dim=1, keepdim=True, unbiased=False) + 1e-5)
        x = x / stdev
        return x, means, stdev

    def _denormalize(self, x, means, stdev, length):
        x = x * stdev[:, 0, :].unsqueeze(1).repeat(1, length, 1)
        x = x + means[:, 0, :].unsqueeze(1).repeat(1, length, 1)
        return x

    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        x_enc, means, stdev = self._normalize(x_enc)
        _, _, n_vars = x_enc.shape

        enc_out = self.enc_embedding(x_enc, x_mark_enc)
        enc_out, attns = self.encoder(enc_out, attn_mask=None)
        dec_out = self.projection(enc_out).permute(0, 2, 1)[:, :, :n_vars]
        dec_out = self._denormalize(dec_out, means, stdev, self.pred_len)
        return dec_out, attns

    def imputation(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask):
        x_enc, means, stdev = self._normalize(x_enc)
        _, length, n_vars = x_enc.shape
        enc_out = self.enc_embedding(x_enc, x_mark_enc)
        enc_out, attns = self.encoder(enc_out, attn_mask=None)
        dec_out = self.projection(enc_out).permute(0, 2, 1)[:, :, :n_vars]
        dec_out = self._denormalize(dec_out, means, stdev, length)
        return dec_out, attns

    def anomaly_detection(self, x_enc):
        x_enc, means, stdev = self._normalize(x_enc)
        _, length, n_vars = x_enc.shape
        enc_out = self.enc_embedding(x_enc, None)
        enc_out, attns = self.encoder(enc_out, attn_mask=None)
        dec_out = self.projection(enc_out).permute(0, 2, 1)[:, :, :n_vars]
        dec_out = self._denormalize(dec_out, means, stdev, length)
        return dec_out, attns

    def classification(self, x_enc, x_mark_enc):
        enc_out = self.enc_embedding(x_enc, None)
        enc_out, attns = self.encoder(enc_out, attn_mask=None)
        output = self.act(enc_out)
        output = self.dropout(output)
        output = output.reshape(output.shape[0], -1)
        output = self.projection(output)
        return output, attns

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        if self.task_name in {'long_term_forecast', 'short_term_forecast'}:
            dec_out, attns = self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)
            if self.output_attention:
                return dec_out[:, -self.pred_len:, :], attns
            return dec_out[:, -self.pred_len:, :]
        if self.task_name == 'imputation':
            dec_out, attns = self.imputation(x_enc, x_mark_enc, x_dec, x_mark_dec, mask)
            if self.output_attention:
                return dec_out, attns
            return dec_out
        if self.task_name == 'anomaly_detection':
            dec_out, attns = self.anomaly_detection(x_enc)
            if self.output_attention:
                return dec_out, attns
            return dec_out
        if self.task_name == 'classification':
            dec_out, attns = self.classification(x_enc, x_mark_enc)
            if self.output_attention:
                return dec_out, attns
            return dec_out
        return None

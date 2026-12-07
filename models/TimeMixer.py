import torch
import torch.nn as nn
import torch.nn.functional as F

from layers.Autoformer_EncDec import series_decomp
from layers.Embed import DataEmbedding_wo_pos
from layers.StandardNorm import Normalize


class DFTSeriesDecomp(nn.Module):
    def __init__(self, top_k=5):
        super(DFTSeriesDecomp, self).__init__()
        self.top_k = int(top_k)

    def forward(self, x):
        xf = torch.fft.rfft(x, dim=1)
        freq = torch.abs(xf)
        if freq.numel() == 0:
            return x, torch.zeros_like(x)
        freq[:, 0, :] = 0
        top_k = max(1, min(self.top_k, freq.shape[1]))
        top_k_freq, _ = torch.topk(freq, k=top_k, dim=1)
        threshold = top_k_freq[:, -1:, :]
        xf = xf.masked_fill(freq < threshold, 0)
        x_season = torch.fft.irfft(xf, n=x.shape[1], dim=1)
        x_trend = x - x_season
        return x_season, x_trend


class MultiScaleSeasonMixing(nn.Module):
    def __init__(self, configs):
        super(MultiScaleSeasonMixing, self).__init__()
        self.down_sampling_layers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(
                    configs.seq_len // (configs.down_sampling_window ** i),
                    configs.seq_len // (configs.down_sampling_window ** (i + 1)),
                ),
                nn.GELU(),
                nn.Linear(
                    configs.seq_len // (configs.down_sampling_window ** (i + 1)),
                    configs.seq_len // (configs.down_sampling_window ** (i + 1)),
                ),
            )
            for i in range(configs.down_sampling_layers)
        ])

    def forward(self, season_list):
        out_high = season_list[0]
        out_low = season_list[1]
        out_season_list = [out_high.permute(0, 2, 1)]
        for i in range(len(season_list) - 1):
            out_low_res = self.down_sampling_layers[i](out_high)
            out_low = out_low + out_low_res
            out_high = out_low
            if i + 2 <= len(season_list) - 1:
                out_low = season_list[i + 2]
            out_season_list.append(out_high.permute(0, 2, 1))
        return out_season_list


class MultiScaleTrendMixing(nn.Module):
    def __init__(self, configs):
        super(MultiScaleTrendMixing, self).__init__()
        self.up_sampling_layers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(
                    configs.seq_len // (configs.down_sampling_window ** (i + 1)),
                    configs.seq_len // (configs.down_sampling_window ** i),
                ),
                nn.GELU(),
                nn.Linear(
                    configs.seq_len // (configs.down_sampling_window ** i),
                    configs.seq_len // (configs.down_sampling_window ** i),
                ),
            )
            for i in reversed(range(configs.down_sampling_layers))
        ])

    def forward(self, trend_list):
        trend_list_reverse = trend_list.copy()
        trend_list_reverse.reverse()
        out_low = trend_list_reverse[0]
        out_high = trend_list_reverse[1]
        out_trend_list = [out_low.permute(0, 2, 1)]
        for i in range(len(trend_list_reverse) - 1):
            out_high_res = self.up_sampling_layers[i](out_low)
            out_high = out_high + out_high_res
            out_low = out_high
            if i + 2 <= len(trend_list_reverse) - 1:
                out_high = trend_list_reverse[i + 2]
            out_trend_list.append(out_low.permute(0, 2, 1))
        out_trend_list.reverse()
        return out_trend_list


class PastDecomposableMixing(nn.Module):
    def __init__(self, configs):
        super(PastDecomposableMixing, self).__init__()
        self.channel_independence = bool(configs.channel_independence)

        if configs.decomp_method == 'moving_avg':
            self.decomposition = series_decomp(configs.moving_avg)
        elif configs.decomp_method == 'dft_decomp':
            self.decomposition = DFTSeriesDecomp(configs.top_k)
        else:
            raise ValueError("decomp_method must be 'moving_avg' or 'dft_decomp'.")

        if not self.channel_independence:
            self.cross_layer = nn.Sequential(
                nn.Linear(configs.d_model, configs.d_ff),
                nn.GELU(),
                nn.Linear(configs.d_ff, configs.d_model),
            )

        self.mixing_multi_scale_season = MultiScaleSeasonMixing(configs)
        self.mixing_multi_scale_trend = MultiScaleTrendMixing(configs)
        self.out_cross_layer = nn.Sequential(
            nn.Linear(configs.d_model, configs.d_ff),
            nn.GELU(),
            nn.Linear(configs.d_ff, configs.d_model),
        )

    def forward(self, x_list):
        length_list = [x.size(1) for x in x_list]
        season_list = []
        trend_list = []
        for x in x_list:
            season, trend = self.decomposition(x)
            if not self.channel_independence:
                season = self.cross_layer(season)
                trend = self.cross_layer(trend)
            season_list.append(season.permute(0, 2, 1))
            trend_list.append(trend.permute(0, 2, 1))

        out_season_list = self.mixing_multi_scale_season(season_list)
        out_trend_list = self.mixing_multi_scale_trend(trend_list)

        out_list = []
        for ori, out_season, out_trend, length in zip(x_list, out_season_list, out_trend_list, length_list):
            out = out_season + out_trend
            if self.channel_independence:
                out = ori + self.out_cross_layer(out)
            out_list.append(out[:, :length, :])
        return out_list


class Model(nn.Module):
    """
    TimeMixer
    Paper link: https://arxiv.org/abs/2405.14616
    """

    def __init__(self, configs):
        super(Model, self).__init__()
        self.configs = configs
        self.task_name = configs.task_name
        self.seq_len = configs.seq_len
        self.label_len = configs.label_len
        self.pred_len = configs.pred_len
        self.down_sampling_window = int(configs.down_sampling_window)
        self.channel_independence = bool(configs.channel_independence)
        self.output_indices = self._coerce_output_indices(
            getattr(configs, 'output_indices', None),
            int(getattr(configs, 'enc_in', 1)),
            int(getattr(configs, 'c_out', 1))
        )
        self.pdm_blocks = nn.ModuleList([PastDecomposableMixing(configs) for _ in range(configs.e_layers)])
        self.preprocess = series_decomp(configs.moving_avg)
        self.enc_in = configs.enc_in
        self.c_out = configs.c_out

        if self.channel_independence:
            self.enc_embedding = DataEmbedding_wo_pos(1, configs.d_model, configs.embed, configs.freq, configs.dropout)
        else:
            self.enc_embedding = DataEmbedding_wo_pos(configs.enc_in, configs.d_model, configs.embed, configs.freq, configs.dropout)

        self.layer = configs.e_layers
        self.normalize_layers = nn.ModuleList([
            Normalize(configs.enc_in, affine=True, non_norm=True if int(configs.use_norm) == 0 else False)
            for _ in range(configs.down_sampling_layers + 1)
        ])

        if self.task_name in {'long_term_forecast', 'short_term_forecast'}:
            self.predict_layers = nn.ModuleList([
                nn.Linear(
                    configs.seq_len // (configs.down_sampling_window ** i),
                    self.pred_len,
                )
                for i in range(configs.down_sampling_layers + 1)
            ])

            if self.channel_independence:
                self.projection_layer = nn.Linear(configs.d_model, 1, bias=True)
            else:
                self.projection_layer = nn.Linear(configs.d_model, configs.c_out, bias=True)
                self.out_res_layers = nn.ModuleList([
                    nn.Linear(
                        configs.seq_len // (configs.down_sampling_window ** i),
                        configs.seq_len // (configs.down_sampling_window ** i),
                    )
                    for i in range(configs.down_sampling_layers + 1)
                ])
                self.regression_layers = nn.ModuleList([
                    nn.Linear(
                        configs.seq_len // (configs.down_sampling_window ** i),
                        self.pred_len,
                    )
                    for i in range(configs.down_sampling_layers + 1)
                ])

        if self.task_name in {'imputation', 'anomaly_detection'}:
            if self.channel_independence:
                self.projection_layer = nn.Linear(configs.d_model, 1, bias=True)
            else:
                self.projection_layer = nn.Linear(configs.d_model, configs.c_out, bias=True)

        if self.task_name == 'classification':
            self.act = F.gelu
            self.dropout = nn.Dropout(configs.dropout)
            self.projection = nn.Linear(configs.d_model * configs.seq_len, configs.num_class)

    def _coerce_output_indices(self, value, num_features, output_dim):
        if value is None:
            raw_items = []
        elif isinstance(value, str):
            raw_items = [item.strip() for item in value.split(',') if item.strip()]
        elif isinstance(value, (list, tuple)):
            raw_items = value
        else:
            raw_items = [value]

        indices = []
        for item in raw_items:
            try:
                idx = int(item)
            except (TypeError, ValueError):
                continue
            if idx < 0:
                idx = num_features + idx
            if 0 <= idx < num_features and idx not in indices:
                indices.append(idx)
        if not indices:
            if output_dim > 1:
                indices = list(range(min(output_dim, num_features)))
            else:
                indices = [num_features - 1]
        return indices[:output_dim]

    def _select_output_channels(self, x):
        if x.shape[-1] == self.c_out:
            return x
        indices = [idx for idx in self.output_indices if 0 <= idx < x.shape[-1]]
        if len(indices) == self.c_out:
            return x[:, :, indices]
        return x[:, :, -self.c_out:]

    def _denorm_output(self, x):
        norm = self.normalize_layers[0]
        if x.shape[-1] == norm.num_features:
            return norm(x, 'denorm')
        if getattr(norm, 'non_norm', False):
            return x
        indices = torch.as_tensor(self.output_indices[:x.shape[-1]], device=x.device, dtype=torch.long)
        stdev = norm.stdev[:, :, indices]
        if getattr(norm, 'subtract_last', False):
            last = norm.last[:, :, indices]
            return x * stdev + last
        mean = norm.mean[:, :, indices]
        return x * stdev + mean

    def out_projection(self, dec_out, i, out_res):
        dec_out = self.projection_layer(dec_out)
        out_res = out_res.permute(0, 2, 1)
        out_res = self.out_res_layers[i](out_res)
        out_res = self.regression_layers[i](out_res).permute(0, 2, 1)
        out_res = self._select_output_channels(out_res)
        dec_out = dec_out + out_res
        return dec_out

    def pre_enc(self, x_list):
        if self.channel_independence:
            return x_list, None
        out1_list = []
        out2_list = []
        for x in x_list:
            x1, x2 = self.preprocess(x)
            out1_list.append(x1)
            out2_list.append(x2)
        return out1_list, out2_list

    def __multi_scale_process_inputs(self, x_enc, x_mark_enc):
        if self.configs.down_sampling_method == 'max':
            down_pool = nn.MaxPool1d(self.configs.down_sampling_window)
        elif self.configs.down_sampling_method == 'avg':
            down_pool = nn.AvgPool1d(self.configs.down_sampling_window)
        elif self.configs.down_sampling_method == 'conv':
            padding = 1 if torch.__version__ >= '1.5.0' else 2
            down_pool = nn.Conv1d(
                in_channels=self.configs.enc_in,
                out_channels=self.configs.enc_in,
                kernel_size=3,
                padding=padding,
                stride=self.configs.down_sampling_window,
                padding_mode='circular',
                bias=False
            )
        else:
            return [x_enc], [x_mark_enc] if x_mark_enc is not None else None

        x_enc = x_enc.permute(0, 2, 1)
        x_enc_ori = x_enc
        x_mark_enc_ori = x_mark_enc
        x_enc_sampling_list = [x_enc.permute(0, 2, 1)]
        x_mark_sampling_list = [x_mark_enc]

        for _ in range(self.configs.down_sampling_layers):
            x_enc_sampling = down_pool(x_enc_ori)
            x_enc_sampling_list.append(x_enc_sampling.permute(0, 2, 1))
            x_enc_ori = x_enc_sampling
            if x_mark_enc is not None:
                x_mark_sampling_list.append(x_mark_enc_ori[:, ::self.configs.down_sampling_window, :])
                x_mark_enc_ori = x_mark_enc_ori[:, ::self.configs.down_sampling_window, :]

        return x_enc_sampling_list, x_mark_sampling_list if x_mark_enc is not None else None

    def future_multi_mixing(self, batch_size, enc_out_list, x_list):
        dec_out_list = []
        if self.channel_independence:
            x_list = x_list[0]
            for i, enc_out in zip(range(len(x_list)), enc_out_list):
                dec_out = self.predict_layers[i](enc_out.permute(0, 2, 1)).permute(0, 2, 1)
                dec_out = self.projection_layer(dec_out)
                dec_out = dec_out.reshape(batch_size, self.c_out, self.pred_len).permute(0, 2, 1).contiguous()
                dec_out_list.append(dec_out)
        else:
            for i, enc_out, out_res in zip(range(len(x_list[0])), enc_out_list, x_list[1]):
                dec_out = self.predict_layers[i](enc_out.permute(0, 2, 1)).permute(0, 2, 1)
                dec_out = self.out_projection(dec_out, i, out_res)
                dec_out_list.append(dec_out)
        return dec_out_list

    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        x_enc, x_mark_enc = self.__multi_scale_process_inputs(x_enc, x_mark_enc)
        x_list = []
        x_mark_list = []
        if x_mark_enc is not None:
            for i, x, x_mark in zip(range(len(x_enc)), x_enc, x_mark_enc):
                batch_size, length, n_vars = x.size()
                x = self.normalize_layers[i](x, 'norm')
                if self.channel_independence:
                    x = x.permute(0, 2, 1).contiguous().reshape(batch_size * n_vars, length, 1)
                    x_mark = x_mark.repeat(n_vars, 1, 1)
                x_list.append(x)
                x_mark_list.append(x_mark)
        else:
            for i, x in zip(range(len(x_enc)), x_enc):
                batch_size, length, n_vars = x.size()
                x = self.normalize_layers[i](x, 'norm')
                if self.channel_independence:
                    x = x.permute(0, 2, 1).contiguous().reshape(batch_size * n_vars, length, 1)
                x_list.append(x)

        enc_out_list = []
        x_list = self.pre_enc(x_list)
        if x_mark_enc is not None:
            for x, x_mark in zip(x_list[0], x_mark_list):
                enc_out_list.append(self.enc_embedding(x, x_mark))
        else:
            for x in x_list[0]:
                enc_out_list.append(self.enc_embedding(x, None))

        for i in range(self.layer):
            enc_out_list = self.pdm_blocks[i](enc_out_list)

        dec_out_list = self.future_multi_mixing(batch_size, enc_out_list, x_list)
        dec_out = torch.stack(dec_out_list, dim=-1).sum(-1)
        dec_out = self._select_output_channels(dec_out)
        dec_out = self._denorm_output(dec_out)
        return dec_out

    def classification(self, x_enc, x_mark_enc):
        x_enc, _ = self.__multi_scale_process_inputs(x_enc, None)
        x_list = x_enc
        enc_out_list = [self.enc_embedding(x, None) for x in x_list]
        for i in range(self.layer):
            enc_out_list = self.pdm_blocks[i](enc_out_list)
        enc_out = enc_out_list[0]
        output = self.act(enc_out)
        output = self.dropout(output)
        output = output * x_mark_enc.unsqueeze(-1)
        output = output.reshape(output.shape[0], -1)
        return self.projection(output)

    def anomaly_detection(self, x_enc):
        batch_size, _, n_vars = x_enc.size()
        x_enc, _ = self.__multi_scale_process_inputs(x_enc, None)
        x_list = []
        for i, x in zip(range(len(x_enc)), x_enc):
            batch_size, length, n_vars = x.size()
            x = self.normalize_layers[i](x, 'norm')
            if self.channel_independence:
                x = x.permute(0, 2, 1).contiguous().reshape(batch_size * n_vars, length, 1)
            x_list.append(x)
        enc_out_list = [self.enc_embedding(x, None) for x in x_list]
        for i in range(self.layer):
            enc_out_list = self.pdm_blocks[i](enc_out_list)
        dec_out = self.projection_layer(enc_out_list[0])
        dec_out = dec_out.reshape(batch_size, self.c_out, -1).permute(0, 2, 1).contiguous()
        dec_out = self._select_output_channels(dec_out)
        dec_out = self._denorm_output(dec_out)
        return dec_out

    def imputation(self, x_enc, x_mark_enc, mask):
        means = torch.sum(x_enc, dim=1) / torch.sum(mask == 1, dim=1)
        means = means.unsqueeze(1).detach()
        x_enc = x_enc - means
        x_enc = x_enc.masked_fill(mask == 0, 0)
        stdev = torch.sqrt(torch.sum(x_enc * x_enc, dim=1) / torch.sum(mask == 1, dim=1) + 1e-5)
        stdev = stdev.unsqueeze(1).detach()
        x_enc = x_enc / stdev

        batch_size, _, n_vars = x_enc.size()
        x_enc, x_mark_enc = self.__multi_scale_process_inputs(x_enc, x_mark_enc)
        x_list = []
        x_mark_list = []
        if x_mark_enc is not None:
            for x, x_mark in zip(x_enc, x_mark_enc):
                batch_size, length, n_vars = x.size()
                if self.channel_independence:
                    x = x.permute(0, 2, 1).contiguous().reshape(batch_size * n_vars, length, 1)
                    x_mark = x_mark.repeat(n_vars, 1, 1)
                x_list.append(x)
                x_mark_list.append(x_mark)
        else:
            for x in x_enc:
                batch_size, length, n_vars = x.size()
                if self.channel_independence:
                    x = x.permute(0, 2, 1).contiguous().reshape(batch_size * n_vars, length, 1)
                x_list.append(x)

        enc_out_list = []
        for idx, x in enumerate(x_list):
            x_mark = x_mark_list[idx] if x_mark_enc is not None else None
            enc_out_list.append(self.enc_embedding(x, x_mark))

        for i in range(self.layer):
            enc_out_list = self.pdm_blocks[i](enc_out_list)

        dec_out = self.projection_layer(enc_out_list[0])
        dec_out = dec_out.reshape(batch_size, self.c_out, -1).permute(0, 2, 1).contiguous()
        dec_out = self._select_output_channels(dec_out)
        dec_out = dec_out * stdev[:, 0, self.output_indices[:dec_out.shape[-1]]].unsqueeze(1).repeat(1, self.seq_len, 1)
        dec_out = dec_out + means[:, 0, self.output_indices[:dec_out.shape[-1]]].unsqueeze(1).repeat(1, self.seq_len, 1)
        return dec_out

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        if self.task_name in {'long_term_forecast', 'short_term_forecast'}:
            return self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)[:, -self.pred_len:, :]
        if self.task_name == 'imputation':
            return self.imputation(x_enc, x_mark_enc, mask)
        if self.task_name == 'anomaly_detection':
            return self.anomaly_detection(x_enc)
        if self.task_name == 'classification':
            return self.classification(x_enc, x_mark_enc)
        raise ValueError('Other tasks not implemented yet')

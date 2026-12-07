import numpy as np
import torch
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path

from tqdm import tqdm
from utils.metrics import compute_forecast_metrics, spectrum_summary

plt.switch_backend('agg')


def adjust_learning_rate(accelerator, optimizer, scheduler, epoch, args, printout=True):
    if args.lradj == 'type1':
        lr_adjust = {epoch: args.learning_rate * (0.5 ** ((epoch - 1) // 1))}
    elif args.lradj == 'type2':
        lr_adjust = {
            2: 5e-5, 4: 1e-5, 6: 5e-6, 8: 1e-6,
            10: 5e-7, 15: 1e-7, 20: 5e-8
        }
    elif args.lradj == 'type3':
        lr_adjust = {epoch: args.learning_rate if epoch < 3 else args.learning_rate * (0.9 ** ((epoch - 3) // 1))}
    elif args.lradj == 'PEMS':
        lr_adjust = {epoch: args.learning_rate * (0.95 ** (epoch // 1))}
    elif args.lradj == 'TST':
        lr_adjust = {epoch: scheduler.get_last_lr()[0]}
    elif args.lradj == 'constant':
        lr_adjust = {epoch: args.learning_rate}
    if epoch in lr_adjust.keys():
        lr = lr_adjust[epoch]
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr
        if printout:
            if accelerator is not None:
                accelerator.print('Updating learning rate to {}'.format(lr))
            else:
                print('Updating learning rate to {}'.format(lr))


class ValidationBestCheckpoint:
    """Save the model weights with the best validation MSE."""

    def __init__(self, accelerator=None):
        self.accelerator = accelerator
        self.best_val_mse = np.inf
        self.best_epoch = 0

    def __call__(self, val_mse, model, path, epoch):
        val_mse = float(val_mse)
        if val_mse >= self.best_val_mse:
            return False

        self.best_val_mse = val_mse
        self.best_epoch = int(epoch)
        ckpt_dir = Path(path)
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        model_to_save = self.accelerator.unwrap_model(model) if self.accelerator is not None else model
        torch.save(model_to_save.state_dict(), ckpt_dir / 'checkpoint')
        return True


def use_prediction_as_input(args):
    return bool(int(getattr(args, 'use_prediction_as_input', 0)))


def get_forecast_horizon(args):
    return max(1, int(getattr(args, 'pred_len', 1)))


def get_target_index(args, num_features):
    if getattr(args, 'features', 'S') == 'MS':
        target_idx = int(getattr(args, 'target_idx', -1))
        if target_idx < 0:
            target_idx = num_features + target_idx
        if target_idx < 0 or target_idx >= num_features:
            target_idx = num_features - 1
        return target_idx
    return 0


def get_output_indices(args, num_features, output_dim=None):
    value = getattr(args, 'output_indices', None)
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
        if getattr(args, 'features', 'S') == 'MS':
            dim = int(output_dim) if output_dim is not None else int(getattr(args, 'c_out', 1))
            if dim > 1:
                indices = list(range(min(dim, num_features)))
            else:
                indices = [get_target_index(args, num_features)]
        else:
            dim = int(output_dim) if output_dim is not None else int(getattr(args, 'c_out', num_features))
            indices = list(range(min(dim, num_features)))

    if output_dim is not None and len(indices) > int(output_dim):
        indices = indices[:int(output_dim)]
    return indices


def select_model_output(args, outputs, target_dim=None):
    if target_dim is None or outputs.shape[-1] == int(target_dim):
        return outputs
    target_dim = int(target_dim)
    if getattr(args, 'features', 'S') == 'MS':
        indices = get_output_indices(args, outputs.shape[-1], target_dim)
        if len(indices) == target_dim and max(indices, default=-1) < outputs.shape[-1]:
            return outputs[:, :, indices]
        if target_dim == 1:
            return outputs[:, :, -1:]
    return outputs[:, :, :target_dim]


def select_future_target(args, batch_y, horizon):
    start = int(args.label_len)
    end = start + int(horizon)
    return batch_y[:, start:end, :]


def build_decoder_input(args, batch_y, steps, device):
    label_len = int(args.label_len)
    label = batch_y[:, :label_len, :]
    zeros = torch.zeros_like(batch_y[:, :int(steps), :])
    return torch.cat([label, zeros], dim=1).float().to(device)


def forward_forecast_once(args, model, batch_x, batch_x_mark, batch_y, batch_y_mark, steps=None):
    steps = get_forecast_horizon(args) if steps is None else int(steps)
    dec_inp = build_decoder_input(args, batch_y, steps, batch_x.device)
    y_mark = None if batch_y_mark is None else batch_y_mark[:, :int(args.label_len) + steps, :]
    outputs = model(batch_x, batch_x_mark, dec_inp, y_mark)
    if getattr(args, 'output_attention', False):
        outputs = outputs[0]

    target_dim = batch_y.shape[-1] if batch_y is not None else getattr(args, 'c_out', None)
    outputs = select_model_output(args, outputs, target_dim)
    return outputs[:, -steps:, :]


def _build_recursive_decoder_from_history(args, current_x, batch_y_mark, steps):
    label_len = int(args.label_len)
    if getattr(args, 'features', 'S') == 'MS':
        output_indices = get_output_indices(args, current_x.shape[-1], getattr(args, 'c_out', None))
        label = current_x[:, -label_len:, output_indices]
    else:
        label = current_x[:, -label_len:, :]
    zeros = torch.zeros(label.shape[0], int(steps), label.shape[-1],
                        device=current_x.device, dtype=current_x.dtype)
    dec_inp = torch.cat([label, zeros], dim=1)
    y_mark = None if batch_y_mark is None else batch_y_mark[:, :label_len + int(steps), :]
    return dec_inp, y_mark


def recursive_forecast(args, model, batch_x, batch_x_mark, batch_y_mark, horizon=None):
    """
    Forecast `pred_len` future steps from the current input window.

    When use_prediction_as_input=0, the whole horizon is predicted from the
    observed input window in one forward pass. When use_prediction_as_input=1,
    each forward pass contributes up to predict_stride future steps, those
    steps are written back into the input window, and the process repeats until
    the requested horizon is generated. predict_stride=1 is one-step feedback.
    """
    horizon = get_forecast_horizon(args) if horizon is None else int(horizon)
    decode_steps = get_forecast_horizon(args)
    feedback_steps = max(1, int(getattr(args, 'predict_stride', 1)))
    current_x = batch_x.clone()
    current_mark = None if batch_x_mark is None else batch_x_mark.clone()
    preds = []

    if not use_prediction_as_input(args):
        steps = min(decode_steps, horizon)
        dec_inp, y_mark = _build_recursive_decoder_from_history(args, current_x, batch_y_mark, steps)
        outputs = model(current_x, current_mark, dec_inp, y_mark)
        if getattr(args, 'output_attention', False):
            outputs = outputs[0]
        outputs = select_model_output(args, outputs, dec_inp.shape[-1])
        return outputs[:, -steps:, :]

    while sum(p.shape[1] for p in preds) < horizon:
        remaining = horizon - sum(p.shape[1] for p in preds)
        steps = min(feedback_steps, remaining)
        dec_inp, y_mark = _build_recursive_decoder_from_history(args, current_x, batch_y_mark, decode_steps)
        outputs = model(current_x, current_mark, dec_inp, y_mark)
        if getattr(args, 'output_attention', False):
            outputs = outputs[0]

        outputs = select_model_output(args, outputs, dec_inp.shape[-1])
        pred_block = outputs[:, :steps, :]
        preds.append(pred_block)

        for step in range(pred_block.shape[1]):
            pred_step = pred_block[:, step:step + 1, :]
            if getattr(args, 'features', 'S') == 'MS':
                output_indices = get_output_indices(args, current_x.shape[-1], pred_step.shape[-1])
                new_row = current_x[:, -1:, :].clone()
                new_row[:, :, output_indices] = pred_step
            else:
                new_row = pred_step
            current_x = torch.cat([current_x[:, 1:, :], new_row], dim=1)

            if current_mark is not None and current_mark.shape[1] > 0:
                new_mark = current_mark[:, -1:, :].clone()
                current_mark = torch.cat([current_mark[:, 1:, :], new_mark], dim=1)

    return torch.cat(preds, dim=1)[:, :horizon, :]


def _forecast_segment_ranges(horizon):
    horizon = int(horizon)
    ranges = [
        ("mse_1_5", 0, min(5, horizon)),
        ("mse_10_30", min(9, horizon), min(30, horizon)),
        ("mse_31_100", min(30, horizon), min(100, horizon)),
        ("mse_100_192", min(99, horizon), min(192, horizon)),
    ]
    return ranges


def vali(args, accelerator, model, vali_data, vali_loader, criterion, mae_metric, return_segments=False, inverse=False):
    del criterion, mae_metric
    squared_error_sum = 0.0
    absolute_error_sum = 0.0
    value_count = 0
    segment_sums = {}
    segment_counts = {}
    model.eval()
    with torch.no_grad():
        for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in tqdm(enumerate(vali_loader)):
            batch_x = batch_x.float().to(accelerator.device)
            batch_y = batch_y.float()

            batch_x_mark = batch_x_mark.float().to(accelerator.device)
            batch_y_mark = batch_y_mark.float().to(accelerator.device)

            outputs = recursive_forecast(args, model, batch_x, batch_x_mark, batch_y_mark)

            outputs, batch_y = accelerator.gather_for_metrics((outputs, batch_y))

            horizon = outputs.shape[1]
            batch_y = select_future_target(args, batch_y, horizon).to(accelerator.device)

            pred = outputs.detach()
            true = batch_y.detach()

            if inverse and vali_data is not None:
                pred_np = _inverse_dataset_values(vali_data, pred.float().cpu().numpy())
                true_np = _inverse_dataset_values(vali_data, true.float().cpu().numpy())
                error_np = np.asarray(pred_np - true_np, dtype=np.float64)
                valid = np.isfinite(error_np)
                squared_error_sum += float(np.sum(error_np[valid] * error_np[valid]))
                absolute_error_sum += float(np.sum(np.abs(error_np[valid])))
                value_count += int(np.sum(valid))
                if return_segments:
                    for name, start, end in _forecast_segment_ranges(error_np.shape[1]):
                        if end <= start:
                            continue
                        segment_error = error_np[:, start:end, :]
                        segment_valid = np.isfinite(segment_error)
                        segment_sums[name] = segment_sums.get(name, 0.0) + float(
                            np.sum(segment_error[segment_valid] * segment_error[segment_valid])
                        )
                        segment_counts[name] = segment_counts.get(name, 0) + int(np.sum(segment_valid))
            else:
                error = pred - true
                squared_error_sum += float(torch.sum(error * error).item())
                absolute_error_sum += float(torch.sum(torch.abs(error)).item())
                value_count += int(error.numel())
                if return_segments:
                    for name, start, end in _forecast_segment_ranges(error.shape[1]):
                        if end <= start:
                            continue
                        segment_error = error[:, start:end, :]
                        segment_sums[name] = segment_sums.get(name, 0.0) + float(
                            torch.sum(segment_error * segment_error).item()
                        )
                        segment_counts[name] = segment_counts.get(name, 0) + int(segment_error.numel())

    value_count = max(value_count, 1)
    total_loss = squared_error_sum / value_count
    total_mae_loss = absolute_error_sum / value_count
    total_rmse_loss = float(np.sqrt(max(total_loss, 0.0)))
    segment_metrics = {
        name: segment_sums[name] / max(segment_counts.get(name, 0), 1)
        for name in segment_sums
    }

    model.train()
    if return_segments:
        return total_loss, total_mae_loss, total_rmse_loss, segment_metrics
    return total_loss, total_mae_loss, total_rmse_loss


def _safe_name(text):
    text = str(text)
    for ch in ['\\', '/', ':', '*', '?', '"', '<', '>', '|', ' ', '\t', '\n']:
        text = text.replace(ch, '_')
    return text


def _get_output_channel_names(args, dataset, output_dim):
    feature_cols = list(getattr(dataset, 'feature_cols', []))
    output_cols = list(getattr(dataset, 'output_cols', []))
    if output_cols:
        names = output_cols[:output_dim]
    elif getattr(args, 'features', 'S') == 'M' and feature_cols:
        names = feature_cols[:output_dim]
    elif getattr(args, 'features', 'S') == 'MS':
        names = [getattr(dataset, 'target', getattr(args, 'target', 'target'))]
    elif feature_cols:
        names = feature_cols[:output_dim]
    else:
        names = [getattr(args, 'target', 'target')]
    while len(names) < output_dim:
        names.append(f'channel_{len(names)}')
    return names[:output_dim]


def _inverse_dataset_values(dataset, values):
    if hasattr(dataset, 'inverse_transform'):
        return dataset.inverse_transform(values)
    return values


def _metadata_value(value):
    try:
        if pd.isna(value):
            return ''
    except Exception:
        pass
    if hasattr(value, 'item'):
        try:
            return value.item()
        except Exception:
            pass
    return value


def _get_dataset_meta_row(dataset, group_id, row_idx):
    if dataset is None or not hasattr(dataset, 'data_meta'):
        return {}
    if group_id < 0 or group_id >= len(dataset.data_meta):
        return {}
    meta = dataset.data_meta[group_id]
    if row_idx < 0 or row_idx >= len(meta):
        return {}
    row = meta.iloc[int(row_idx)].to_dict()
    return {str(key): _metadata_value(value) for key, value in row.items()}


def _full_curve_metadata_rows(args, dataset, horizon_index=0, uses_prediction_input=False):
    rows = []
    if dataset is None or not hasattr(dataset, 'data_meta'):
        return rows

    if uses_prediction_input:
        if not hasattr(dataset, 'data_y'):
            return rows
        stride = max(1, int(getattr(args, 'predict_stride', 1)))
        for group_id, data_y in enumerate(dataset.data_y):
            for cursor in range(int(args.seq_len), len(data_y), stride):
                block_steps = min(stride, len(data_y) - cursor)
                for offset in range(block_steps):
                    rows.append(_get_dataset_meta_row(dataset, group_id, cursor + offset))
        return rows

    if not hasattr(dataset, 'index_map'):
        return rows
    h_idx = int(horizon_index)
    for group_id, s_begin in dataset.index_map:
        row_idx = int(s_begin) + int(args.seq_len) + h_idx
        rows.append(_get_dataset_meta_row(dataset, group_id, row_idx))
    return rows


def _feedback_full_curve_predictions(args, accelerator, model, dataset):
    if dataset is None or not hasattr(dataset, 'data_x') or not hasattr(dataset, 'data_y'):
        return None, None
    if not isinstance(dataset.data_x, list) or not isinstance(dataset.data_y, list):
        return None, None

    pred_chunks = []
    true_chunks = []
    model_device = accelerator.device

    for group_id, data_x in enumerate(dataset.data_x):
        data_y = dataset.data_y[group_id]
        if len(data_x) <= int(args.seq_len):
            continue

        current_x = torch.as_tensor(data_x[:int(args.seq_len)], dtype=torch.float32, device=model_device).unsqueeze(0)
        mark_dim = 4
        if hasattr(dataset, 'data_stamp') and len(dataset.data_stamp) > group_id and len(dataset.data_stamp[group_id]) > 0:
            mark_dim = int(dataset.data_stamp[group_id].shape[-1])
        current_mark = torch.zeros((1, int(args.seq_len), mark_dim), dtype=torch.float32, device=model_device)

        cursor = int(args.seq_len)
        stride = max(1, int(getattr(args, 'predict_stride', 1)))
        while cursor < len(data_y):
            remaining = len(data_y) - cursor
            block_steps = min(stride, remaining)
            y_mark = torch.zeros(
                (1, int(args.label_len) + get_forecast_horizon(args), mark_dim),
                dtype=torch.float32,
                device=model_device
            )
            outputs = recursive_forecast(args, model, current_x, current_mark, y_mark, horizon=block_steps)
            outputs = outputs[:, :block_steps, :]

            pred_np = outputs.detach().float().cpu().numpy()[0]
            true_np = np.asarray(data_y[cursor:cursor + block_steps], dtype=np.float32)
            pred_chunks.append(pred_np)
            true_chunks.append(true_np)

            for step in range(block_steps):
                pred_step = outputs[:, step:step + 1, :]
                if getattr(args, 'features', 'S') == 'MS':
                    output_indices = get_output_indices(args, current_x.shape[-1], pred_step.shape[-1])
                    new_row = current_x[:, -1:, :].clone()
                    new_row[:, :, output_indices] = pred_step
                else:
                    new_row = pred_step
                current_x = torch.cat([current_x[:, 1:, :], new_row], dim=1)

                if current_mark.shape[1] > 0:
                    new_mark = current_mark[:, -1:, :].clone()
                    current_mark = torch.cat([current_mark[:, 1:, :], new_mark], dim=1)

            cursor += stride

    if not pred_chunks:
        return None, None
    return np.concatenate(pred_chunks, axis=0), np.concatenate(true_chunks, axis=0)


def _window_bounds(length, center, window):
    window = max(16, min(int(window), int(length)))
    start = max(0, int(center) - window // 2)
    end = min(int(length), start + window)
    start = max(0, end - window)
    return start, end


def _safe_nanargmax(values):
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return 0
    if not np.any(np.isfinite(arr)):
        return 0
    return int(np.nanargmax(arr))


def _select_zoom_centers(true_values, pred_values, window):
    true_values = np.asarray(true_values, dtype=float)
    pred_values = np.asarray(pred_values, dtype=float)
    center_peak = _safe_nanargmax(np.abs(true_values - np.nanmedian(true_values)))

    if true_values.size > 1:
        diff_scores = np.abs(np.diff(true_values))
        center_fluct = min(true_values.size - 1, _safe_nanargmax(diff_scores) + 1)
    else:
        center_fluct = center_peak

    if abs(center_peak - center_fluct) < max(8, window // 3):
        residual_scores = np.abs(true_values - pred_values)
        candidates = np.argsort(np.nan_to_num(residual_scores, nan=-np.inf))[::-1]
        for idx in candidates:
            if abs(int(idx) - center_peak) >= max(8, window // 3):
                center_fluct = int(idx)
                break

    return center_peak, center_fluct


def _local_region_summary(true_values, pred_values, start, end):
    local_true = np.asarray(true_values[start:end], dtype=float)
    local_pred = np.asarray(pred_values[start:end], dtype=float)
    metrics = compute_forecast_metrics(local_pred, local_true, peak_quantile=0.9, acf_max_lag=min(32, max(8, end - start - 1)))
    slope_corr = float("nan")
    if local_true.size > 2:
        slope_true = np.diff(local_true)
        slope_pred = np.diff(local_pred)
        valid = np.isfinite(slope_true) & np.isfinite(slope_pred)
        if np.sum(valid) > 2 and np.std(slope_true[valid]) > 1e-12 and np.std(slope_pred[valid]) > 1e-12:
            slope_corr = float(np.corrcoef(slope_true[valid], slope_pred[valid])[0, 1])

    peak_offset = _safe_nanargmax(np.abs(local_true - np.nanmedian(local_true)))
    peak_index = start + peak_offset
    peak_true = float(local_true[peak_offset]) if local_true.size > 0 else float("nan")
    peak_pred = float(local_pred[peak_offset]) if local_pred.size > 0 else float("nan")

    summary = {
        "start": int(start),
        "end": int(end),
        "center": int((start + end) // 2),
        "peak_index": int(peak_index),
        "peak_true": peak_true,
        "peak_pred": peak_pred,
        "peak_abs_error": abs(peak_true - peak_pred) if np.isfinite(peak_true) and np.isfinite(peak_pred) else float("nan"),
        "slope_corr": slope_corr,
    }
    summary.update(metrics)
    return summary


def _distribution_comment(metrics):
    skew_true = metrics.get("skew_true", float("nan"))
    skew_pred = metrics.get("skew_pred", float("nan"))
    kurt_true = metrics.get("kurt_true", float("nan"))
    kurt_pred = metrics.get("kurt_pred", float("nan"))
    comments = []
    if np.isfinite(kurt_true) and np.isfinite(kurt_pred):
        if kurt_pred + 0.2 < kurt_true:
            comments.append("prediction is smoother than the ground-truth burst profile")
        elif kurt_pred > kurt_true + 0.2:
            comments.append("prediction is sharper than the ground truth")
    if np.isfinite(skew_true) and np.isfinite(skew_pred):
        if abs(skew_pred - skew_true) < 0.1:
            comments.append("tail asymmetry is close to the ground truth")
        elif skew_pred < skew_true:
            comments.append("prediction underestimates the right-tail heaviness")
        else:
            comments.append("prediction exaggerates the right-tail asymmetry")
    return "; ".join(comments) if comments else "distribution-shape comparison is inconclusive"


def _spectrum_comment(true_spec, pred_spec):
    peak_true = true_spec.get("peak_freq", float("nan"))
    peak_pred = pred_spec.get("peak_freq", float("nan"))
    bw_true = true_spec.get("bandwidth", float("nan"))
    bw_pred = pred_spec.get("bandwidth", float("nan"))
    comments = []
    if np.isfinite(peak_true) and np.isfinite(peak_pred):
        if abs(peak_true - peak_pred) < 1e-3:
            comments.append("dominant low-frequency peak is well aligned")
        elif peak_pred < peak_true:
            comments.append("predicted spectrum shifts slightly toward lower frequency")
        else:
            comments.append("predicted spectrum shifts slightly toward higher frequency")
    if np.isfinite(bw_true) and np.isfinite(bw_pred):
        if bw_pred + 1e-3 < bw_true:
            comments.append("spectral spreading is underestimated")
        elif bw_pred > bw_true + 1e-3:
            comments.append("spectral spreading is overestimated")
        else:
            comments.append("spectral spreading is close to the ground truth")
    return "; ".join(comments) if comments else "spectral comparison is inconclusive"


def _write_curve_analysis_report(report_path, channel_name, metrics, peak_summary, fluct_summary, true_spec, pred_spec):
    lines = [
        f"Channel: {channel_name}",
        (
            "Global metrics: "
            f"MAE={metrics.get('mae', float('nan')):.6f}, "
            f"RMSE={metrics.get('rmse', float('nan')):.6f}, "
            f"Pearson={metrics.get('pearson', float('nan')):.6f}, "
            f"Peak-MAE@90%={metrics.get('peak_mae', float('nan')):.6f}, "
            f"Spectral-MAE={metrics.get('spectral_mae_db', float('nan')):.6f} dB, "
            f"ACF-MAE={metrics.get('acf_mae', float('nan')):.6f}"
        ),
        (
            "Peak-region zoom: "
            f"window=[{peak_summary['start']}, {peak_summary['end']}), "
            f"local_MAE={peak_summary.get('mae', float('nan')):.6f}, "
            f"local_Pearson={peak_summary.get('pearson', float('nan')):.6f}, "
            f"true_peak={peak_summary.get('peak_true', float('nan')):.6f}, "
            f"pred_at_peak={peak_summary.get('peak_pred', float('nan')):.6f}, "
            f"peak_abs_error={peak_summary.get('peak_abs_error', float('nan')):.6f}"
        ),
        (
            "Rapid-fluctuation zoom: "
            f"window=[{fluct_summary['start']}, {fluct_summary['end']}), "
            f"local_MAE={fluct_summary.get('mae', float('nan')):.6f}, "
            f"local_Pearson={fluct_summary.get('pearson', float('nan')):.6f}, "
            f"slope_corr={fluct_summary.get('slope_corr', float('nan')):.6f}"
        ),
        (
            "Distribution profile: "
            f"skew(true/pred)={metrics.get('skew_true', float('nan')):.6f}/"
            f"{metrics.get('skew_pred', float('nan')):.6f}, "
            f"kurtosis(true/pred)={metrics.get('kurt_true', float('nan')):.6f}/"
            f"{metrics.get('kurt_pred', float('nan')):.6f}; "
            f"{_distribution_comment(metrics)}."
        ),
        (
            "Spectrum profile: "
            f"peak_freq(true/pred)={true_spec.get('peak_freq', float('nan')):.6f}/"
            f"{pred_spec.get('peak_freq', float('nan')):.6f}, "
            f"bandwidth(true/pred)={true_spec.get('bandwidth', float('nan')):.6f}/"
            f"{pred_spec.get('bandwidth', float('nan')):.6f}; "
            f"{_spectrum_comment(true_spec, pred_spec)}."
        ),
    ]
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def visualize_full_test_curve(args, accelerator, model, data_loader, split_name, epoch, save_dir,
                              horizon_index=0, max_points=0, inverse=False):
    """
    Save a continuous prediction curve over an entire validation/test split.

    Every sliding-window sample contributes one aligned point to the curve. For
    multi-step or rolling-recursive forecasting, `horizon_index` selects which
    future step to draw.
    """
    import csv
    import json
    import os

    is_main_process = accelerator.is_local_main_process
    if is_main_process:
        os.makedirs(save_dir, exist_ok=True)
    model.eval()

    pred_chunks = []
    true_chunks = []
    dataset = getattr(data_loader, 'dataset', None)
    requested_horizon_index = int(horizon_index)
    effective_horizon_index = requested_horizon_index

    with torch.no_grad():
        if use_prediction_as_input(args):
            pred, true = _feedback_full_curve_predictions(args, accelerator, model, dataset)
            if pred is not None and true is not None:
                pred_chunks.append(pred)
                true_chunks.append(true)
        else:
            for batch_x, batch_y, batch_x_mark, batch_y_mark in data_loader:
                batch_x = batch_x.float().to(accelerator.device)
                batch_y = batch_y.float()
                batch_x_mark = batch_x_mark.float().to(accelerator.device)
                batch_y_mark = batch_y_mark.float().to(accelerator.device)

                outputs = recursive_forecast(args, model, batch_x, batch_x_mark, batch_y_mark)

                outputs, batch_y = accelerator.gather_for_metrics((outputs, batch_y))
                horizon = outputs.shape[1]
                target_y = select_future_target(args, batch_y, horizon).to(outputs.device)
                h_idx = min(max(requested_horizon_index, 0), max(horizon - 1, 0))
                effective_horizon_index = h_idx

                pred_chunks.append(outputs[:, h_idx, :].detach().float().cpu().numpy())
                true_chunks.append(target_y[:, h_idx, :].detach().float().cpu().numpy())

    if not pred_chunks:
        model.train()
        return [], {}

    pred = np.concatenate(pred_chunks, axis=0)
    true = np.concatenate(true_chunks, axis=0)

    if not is_main_process:
        model.train()
        return [], {}

    if inverse:
        if dataset is not None:
            pred = _inverse_dataset_values(dataset, pred)
            true = _inverse_dataset_values(dataset, true)

    if max_points and int(max_points) > 0:
        max_points = int(max_points)
        pred = pred[:max_points]
        true = true[:max_points]

    metadata_rows = _full_curve_metadata_rows(
        args,
        dataset,
        horizon_index=effective_horizon_index,
        uses_prediction_input=use_prediction_as_input(args),
    )
    if metadata_rows:
        metadata_rows = metadata_rows[:pred.shape[0]]

    channel_names = _get_output_channel_names(args, getattr(data_loader, 'dataset', None), pred.shape[-1])
    metrics = compute_forecast_metrics(pred, true, peak_quantile=0.90, acf_max_lag=64)
    metrics.update({
        'horizon_index': int(effective_horizon_index),
        'requested_horizon_index': int(requested_horizon_index),
        'effective_horizon_index': int(effective_horizon_index),
        'inverse_scale': bool(inverse),
    })

    mse_by_channel = {}
    mae_by_channel = {}
    rmse_by_channel = {}
    pearson_by_channel = {}
    peak_mae_by_channel = {}
    spectral_mae_db_by_channel = {}
    acf_mae_by_channel = {}
    for ch, name in enumerate(channel_names):
        channel_metrics = compute_forecast_metrics(pred[:, ch], true[:, ch], peak_quantile=0.90, acf_max_lag=64)
        mse_by_channel[name] = float(channel_metrics.get('mse', float('nan')))
        mae_by_channel[name] = float(channel_metrics.get('mae', float('nan')))
        rmse_by_channel[name] = float(channel_metrics.get('rmse', float('nan')))
        pearson_by_channel[name] = float(channel_metrics.get('pearson', float('nan')))
        peak_mae_by_channel[name] = float(channel_metrics.get('peak_mae', float('nan')))
        spectral_mae_db_by_channel[name] = float(channel_metrics.get('spectral_mae_db', float('nan')))
        acf_mae_by_channel[name] = float(channel_metrics.get('acf_mae', float('nan')))

    metrics.update({
        'mse_by_channel': mse_by_channel,
        'mae_by_channel': mae_by_channel,
        'rmse_by_channel': rmse_by_channel,
        'pearson_by_channel': pearson_by_channel,
        'peak_mae_by_channel': peak_mae_by_channel,
        'spectral_mae_db_by_channel': spectral_mae_db_by_channel,
        'acf_mae_by_channel': acf_mae_by_channel,
    })

    paths = []
    x = np.arange(pred.shape[0])
    num_channels = pred.shape[-1]
    fig_height = max(2.4 * num_channels, 3.2)
    fig, axes = plt.subplots(num_channels, 1, figsize=(10.5, fig_height), sharex=True)
    if num_channels == 1:
        axes = [axes]

    for ch, ax in enumerate(axes):
        ax.plot(x, true[:, ch], color='#1f77b4', linewidth=1.0, label='Ground truth')
        ax.plot(x, pred[:, ch], color='#d62728', linewidth=1.0, linestyle='--', label='Prediction')
        ax.set_ylabel(channel_names[ch])
        ax.set_title(
            (
                f"{channel_names[ch]} | MSE={mse_by_channel[channel_names[ch]]:.4g}, "
                f"MAE={mae_by_channel[channel_names[ch]]:.4g}, "
                f"Pearson={pearson_by_channel[channel_names[ch]]:.4g}"
            ),
            fontsize=9
        )
        ax.grid(alpha=0.25)
        if ch == 0:
            ax.legend(loc='best', frameon=False, fontsize=8)
    axes[-1].set_xlabel('Sliding-window sample index')
    fig.suptitle(f'{split_name} full prediction curve | epoch {epoch} | horizon step {int(effective_horizon_index) + 1}')
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    fig_path = os.path.join(save_dir, f'epoch_{epoch:03d}_{_safe_name(split_name)}_full_curve.png')
    os.makedirs(os.path.dirname(fig_path), exist_ok=True)
    fig.savefig(fig_path, dpi=220, bbox_inches='tight')
    plt.close(fig)
    paths.append(fig_path)

    focus_channel = 0
    focus_name = channel_names[focus_channel]
    focus_true = np.asarray(true[:, focus_channel], dtype=float)
    focus_pred = np.asarray(pred[:, focus_channel], dtype=float)
    zoom_window = max(80, min(240, pred.shape[0] // 8 if pred.shape[0] > 0 else 80))
    peak_center, fluct_center = _select_zoom_centers(focus_true, focus_pred, zoom_window)
    peak_start, peak_end = _window_bounds(len(focus_true), peak_center, zoom_window)
    fluct_start, fluct_end = _window_bounds(len(focus_true), fluct_center, zoom_window)
    peak_summary = _local_region_summary(focus_true, focus_pred, peak_start, peak_end)
    fluct_summary = _local_region_summary(focus_true, focus_pred, fluct_start, fluct_end)
    true_spec = spectrum_summary(focus_true)
    pred_spec = spectrum_summary(focus_pred)

    analysis_fig = plt.figure(figsize=(12.0, 11.0))
    grid = analysis_fig.add_gridspec(4, 2, height_ratios=[2.0, 1.2, 1.2, 1.0])
    ax_full = analysis_fig.add_subplot(grid[0, :])
    ax_peak = analysis_fig.add_subplot(grid[1, 0])
    ax_fluct = analysis_fig.add_subplot(grid[1, 1])
    ax_dist = analysis_fig.add_subplot(grid[2, 0])
    ax_spec = analysis_fig.add_subplot(grid[2, 1])
    ax_text = analysis_fig.add_subplot(grid[3, :])

    ax_full.plot(x, focus_true, color='#1f77b4', linewidth=1.0, label='Ground truth')
    ax_full.plot(x, focus_pred, color='#d62728', linewidth=1.0, linestyle='--', label='Prediction')
    ax_full.axvspan(peak_start, peak_end, color='#2ca02c', alpha=0.10, label='Peak zoom')
    ax_full.axvspan(fluct_start, fluct_end, color='#ff7f0e', alpha=0.10, label='Fluctuation zoom')
    ax_full.set_title(
        (
            f"{split_name} full prediction analysis | {focus_name} | "
            f"RMSE={metrics.get('rmse', float('nan')):.4g}, "
            f"Pearson={metrics.get('pearson', float('nan')):.4g}, "
            f"Peak-MAE@90%={metrics.get('peak_mae', float('nan')):.4g}"
        )
    )
    ax_full.set_ylabel(focus_name)
    ax_full.grid(alpha=0.25)
    ax_full.legend(loc='best', frameon=False, fontsize=8)

    peak_x = np.arange(peak_start, peak_end)
    ax_peak.plot(peak_x, focus_true[peak_start:peak_end], color='#1f77b4', linewidth=1.1)
    ax_peak.plot(peak_x, focus_pred[peak_start:peak_end], color='#d62728', linewidth=1.1, linestyle='--')
    ax_peak.set_title(
        (
            f"Peak zoom | local MAE={peak_summary.get('mae', float('nan')):.4g}, "
            f"local Pearson={peak_summary.get('pearson', float('nan')):.4g}"
        ),
        fontsize=9
    )
    ax_peak.grid(alpha=0.25)

    fluct_x = np.arange(fluct_start, fluct_end)
    ax_fluct.plot(fluct_x, focus_true[fluct_start:fluct_end], color='#1f77b4', linewidth=1.1)
    ax_fluct.plot(fluct_x, focus_pred[fluct_start:fluct_end], color='#d62728', linewidth=1.1, linestyle='--')
    ax_fluct.set_title(
        (
            f"Rapid-fluctuation zoom | local MAE={fluct_summary.get('mae', float('nan')):.4g}, "
            f"slope corr={fluct_summary.get('slope_corr', float('nan')):.4g}"
        ),
        fontsize=9
    )
    ax_fluct.grid(alpha=0.25)

    dist_true = focus_true[np.isfinite(focus_true)]
    dist_pred = focus_pred[np.isfinite(focus_pred)]
    if dist_true.size > 0:
        bins = min(80, max(20, dist_true.size // 40))
        ax_dist.hist(dist_true, bins=bins, density=True, alpha=0.55, color='#1f77b4', label='Ground truth')
        ax_dist.hist(dist_pred, bins=bins, density=True, alpha=0.45, color='#d62728', label='Prediction')
    ax_dist.set_title(
        (
            f"Amplitude distribution | skew diff={metrics.get('skew_diff', float('nan')):.4g}, "
            f"kurt diff={metrics.get('kurt_diff', float('nan')):.4g}"
        ),
        fontsize=9
    )
    ax_dist.set_xlabel(focus_name)
    ax_dist.set_ylabel('Density')
    ax_dist.grid(alpha=0.25)
    ax_dist.legend(loc='best', frameon=False, fontsize=8)

    if true_spec["freq"].size > 0 and pred_spec["freq"].size > 0:
        n_spec = min(true_spec["freq"].size, pred_spec["freq"].size)
        ax_spec.plot(true_spec["freq"][:n_spec], true_spec["power_db"][:n_spec], color='#1f77b4', linewidth=1.1, label='Ground truth')
        ax_spec.plot(pred_spec["freq"][:n_spec], pred_spec["power_db"][:n_spec], color='#d62728', linewidth=1.1, linestyle='--', label='Prediction')
    ax_spec.set_title(
        (
            f"Spectrum | spectral MAE={metrics.get('spectral_mae_db', float('nan')):.4g} dB, "
            f"ACF-MAE={metrics.get('acf_mae', float('nan')):.4g}"
        ),
        fontsize=9
    )
    ax_spec.set_xlabel('Normalized frequency')
    ax_spec.set_ylabel('Power (dB)')
    ax_spec.grid(alpha=0.25)
    ax_spec.legend(loc='best', frameon=False, fontsize=8)

    ax_text.axis('off')
    analysis_text = "\n".join([
        (
            f"Global: MAE={metrics.get('mae', float('nan')):.6f}, "
            f"RMSE={metrics.get('rmse', float('nan')):.6f}, "
            f"Pearson={metrics.get('pearson', float('nan')):.6f}, "
            f"Peak-MAE@90%={metrics.get('peak_mae', float('nan')):.6f}"
        ),
        (
            f"Peak region [{peak_start}, {peak_end}): true_peak={peak_summary.get('peak_true', float('nan')):.6f}, "
            f"pred_at_peak={peak_summary.get('peak_pred', float('nan')):.6f}, "
            f"peak_abs_error={peak_summary.get('peak_abs_error', float('nan')):.6f}"
        ),
        (
            f"Rapid fluctuation [{fluct_start}, {fluct_end}): local Pearson={fluct_summary.get('pearson', float('nan')):.6f}, "
            f"slope_corr={fluct_summary.get('slope_corr', float('nan')):.6f}"
        ),
        f"Distribution: {_distribution_comment(metrics)}.",
        f"Spectrum: {_spectrum_comment(true_spec, pred_spec)}.",
    ])
    ax_text.text(0.01, 0.98, analysis_text, va='top', ha='left', fontsize=9, family='monospace')

    analysis_fig.tight_layout()
    analysis_path = os.path.join(save_dir, f'epoch_{epoch:03d}_{_safe_name(split_name)}_full_curve_analysis.png')
    analysis_fig.savefig(analysis_path, dpi=220, bbox_inches='tight')
    plt.close(analysis_fig)
    paths.append(analysis_path)

    csv_path = os.path.join(save_dir, f'epoch_{epoch:03d}_{_safe_name(split_name)}_full_curve.csv')
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    with open(csv_path, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        header = ['index']
        meta_names = []
        if metadata_rows:
            for row in metadata_rows:
                for name in row.keys():
                    if name not in meta_names:
                        meta_names.append(name)
            header.extend([f'meta_{name}' for name in meta_names])
        for name in channel_names:
            header.extend([f'true_{name}', f'pred_{name}'])
        writer.writerow(header)
        for idx in range(pred.shape[0]):
            row = [idx]
            if metadata_rows:
                meta = metadata_rows[idx] if idx < len(metadata_rows) else {}
                row.extend([meta.get(name, '') for name in meta_names])
            for ch in range(num_channels):
                row.extend([float(true[idx, ch]), float(pred[idx, ch])])
            writer.writerow(row)
    paths.append(csv_path)

    metrics_path = os.path.join(save_dir, f'epoch_{epoch:03d}_{_safe_name(split_name)}_full_curve_metrics.json')
    with open(metrics_path, 'w', encoding='utf-8') as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    paths.append(metrics_path)

    report_path = os.path.join(save_dir, f'epoch_{epoch:03d}_{_safe_name(split_name)}_full_curve_analysis.txt')
    _write_curve_analysis_report(report_path, focus_name, metrics, peak_summary, fluct_summary, true_spec, pred_spec)
    paths.append(report_path)

    model.train()
    return paths, metrics


def test(args, accelerator, model, train_loader, vali_loader, criterion):
    raise NotImplementedError(
        "utils.tools.test() is a legacy helper for old dataset-specific evaluation paths and "
        "is not used by the current training pipeline. Use utils.tools.vali() / recursive_forecast() instead."
    )


def load_content(args):
    prompt_dir = Path(__file__).resolve().parents[1] / 'dataset' / 'prompt_bank'
    aliases = {}

    data_name = str(getattr(args, 'data', '') or '').strip()
    candidate_names = []
    if 'ETT' in data_name:
        candidate_names.append('ETT')
    aliased_name = aliases.get(data_name, data_name)
    candidate_names.append(aliased_name)
    if aliased_name != data_name:
        candidate_names.append(data_name)

    seen = set()
    for name in candidate_names:
        if not name or name in seen:
            continue
        seen.add(name)
        prompt_path = prompt_dir / f'{name}.txt'
        if prompt_path.exists():
            content = prompt_path.read_text(encoding='utf-8').strip()
            if content:
                return content

    return (
        f"{data_name or 'This dataset'} is used for time-series forecasting. "
        "The model receives historical observations and predicts future values."
    )

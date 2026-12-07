import math

import numpy as np


def _as_2d(values):
    arr = np.asarray(values, dtype=float)
    if arr.ndim == 0:
        return arr.reshape(1, 1)
    if arr.ndim == 1:
        return arr.reshape(-1, 1)
    if arr.ndim == 2:
        return arr
    return arr.reshape(-1, arr.shape[-1])


def _valid_channel_pair(pred, true, channel):
    y_pred = pred[:, channel]
    y_true = true[:, channel]
    mask = np.isfinite(y_pred) & np.isfinite(y_true)
    return y_pred[mask], y_true[mask]


def _safe_mean(values):
    if len(values) == 0:
        return float("nan")
    return float(np.mean(values))


def _normalized_autocorr(values, max_lag=64):
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    if x.size < 4:
        return np.array([])
    x = x - np.mean(x)
    denom = np.dot(x, x)
    if denom <= 1e-12:
        return np.array([])
    max_lag = max(1, min(int(max_lag), x.size - 1))
    corr = np.correlate(x, x, mode="full")[x.size - 1:x.size + max_lag]
    return corr / max(corr[0], 1e-12)


def spectrum_summary(values, sample_spacing=1.0):
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    if x.size < 8:
        return {
            "freq": np.array([]),
            "power_db": np.array([]),
            "power": np.array([]),
            "peak_freq": float("nan"),
            "centroid": float("nan"),
            "bandwidth": float("nan"),
        }

    x = x - np.mean(x)
    window = np.hanning(x.size)
    power = np.abs(np.fft.rfft(x * window)) ** 2
    freq = np.fft.rfftfreq(x.size, d=float(sample_spacing))
    power_sum = float(np.sum(power))
    if power_sum <= 1e-12:
        centroid = float("nan")
        bandwidth = float("nan")
    else:
        weights = power / power_sum
        centroid = float(np.sum(freq * weights))
        bandwidth = float(np.sqrt(np.sum(((freq - centroid) ** 2) * weights)))
    peak_freq = float(freq[int(np.argmax(power))]) if power.size > 0 else float("nan")
    return {
        "freq": freq,
        "power_db": 10.0 * np.log10(power + 1e-12),
        "power": power,
        "peak_freq": peak_freq,
        "centroid": centroid,
        "bandwidth": bandwidth,
    }


def _moment_skewness(values):
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    if x.size < 3:
        return float("nan")
    std = float(np.std(x))
    if std <= 1e-12:
        return 0.0
    z = (x - np.mean(x)) / std
    return float(np.mean(z ** 3))


def _moment_kurtosis(values):
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    if x.size < 4:
        return float("nan")
    std = float(np.std(x))
    if std <= 1e-12:
        return 0.0
    z = (x - np.mean(x)) / std
    return float(np.mean(z ** 4) - 3.0)


def RSE(pred, true):
    pred = np.asarray(pred, dtype=float)
    true = np.asarray(true, dtype=float)
    denom = np.sqrt(np.sum((true - true.mean()) ** 2))
    return np.sqrt(np.sum((true - pred) ** 2)) / max(denom, 1e-12)


def CORR(pred, true):
    pred = _as_2d(pred)
    true = _as_2d(true)
    values = []
    for channel in range(true.shape[1]):
        y_pred, y_true = _valid_channel_pair(pred, true, channel)
        if y_true.size < 3:
            continue
        std_true = float(np.std(y_true))
        std_pred = float(np.std(y_pred))
        if std_true <= 1e-12 or std_pred <= 1e-12:
            continue
        values.append(float(np.corrcoef(y_true, y_pred)[0, 1]))
    return _safe_mean(values)


def MAE(pred, true):
    pred = np.asarray(pred, dtype=float)
    true = np.asarray(true, dtype=float)
    return float(np.mean(np.abs(pred - true)))


def MSE(pred, true):
    pred = np.asarray(pred, dtype=float)
    true = np.asarray(true, dtype=float)
    return float(np.mean((pred - true) ** 2))


def RMSE(pred, true):
    return float(math.sqrt(MSE(pred, true)))


def MAPE(pred, true):
    pred = np.asarray(pred, dtype=float)
    true = np.asarray(true, dtype=float)
    denom = np.abs(true)
    ratio = np.full_like(denom, np.nan, dtype=float)
    mask = denom > 1e-12
    ratio[mask] = np.abs(pred[mask] - true[mask]) / denom[mask]
    return float(np.nanmean(ratio))


def MSPE(pred, true):
    pred = np.asarray(pred, dtype=float)
    true = np.asarray(true, dtype=float)
    denom = np.abs(true)
    ratio = np.full_like(denom, np.nan, dtype=float)
    mask = denom > 1e-12
    ratio[mask] = (pred[mask] - true[mask]) / denom[mask]
    return float(np.nanmean(np.square(ratio)))


def compute_forecast_metrics(pred, true, peak_quantile=0.9, acf_max_lag=64):
    pred = _as_2d(pred)
    true = _as_2d(true)

    if pred.shape != true.shape:
        raise ValueError(f"pred and true must share the same shape, got {pred.shape} vs {true.shape}")

    mae_vals = []
    mse_vals = []
    rmse_vals = []
    smape_vals = []
    pearson_vals = []
    peak_mae_vals = []
    peak_rmse_vals = []
    spectral_mae_vals = []
    acf_mae_vals = []
    skew_true_vals = []
    skew_pred_vals = []
    kurt_true_vals = []
    kurt_pred_vals = []
    valid_points = 0

    for channel in range(true.shape[1]):
        y_pred, y_true = _valid_channel_pair(pred, true, channel)
        if y_true.size == 0:
            continue
        valid_points += int(y_true.size)

        err = y_pred - y_true
        mae_vals.append(float(np.mean(np.abs(err))))
        mse_vals.append(float(np.mean(err ** 2)))
        rmse_vals.append(float(math.sqrt(mse_vals[-1])))

        denom = np.abs(y_true) + np.abs(y_pred)
        smape = np.full_like(denom, np.nan, dtype=float)
        mask = denom > 1e-8
        smape[mask] = 2.0 * np.abs(err[mask]) / denom[mask]
        smape_vals.append(float(np.nanmean(smape)))

        std_true = float(np.std(y_true))
        std_pred = float(np.std(y_pred))
        if y_true.size > 2 and std_true > 1e-12 and std_pred > 1e-12:
            pearson_vals.append(float(np.corrcoef(y_true, y_pred)[0, 1]))

        threshold = float(np.quantile(np.abs(y_true), float(peak_quantile)))
        peak_mask = np.abs(y_true) >= threshold
        if np.any(peak_mask):
            peak_err = err[peak_mask]
            peak_mae_vals.append(float(np.mean(np.abs(peak_err))))
            peak_rmse_vals.append(float(math.sqrt(np.mean(peak_err ** 2))))

        spec_true = spectrum_summary(y_true)
        spec_pred = spectrum_summary(y_pred)
        n = min(spec_true["power_db"].size, spec_pred["power_db"].size)
        if n > 0:
            spectral_mae_vals.append(float(np.mean(np.abs(spec_true["power_db"][:n] - spec_pred["power_db"][:n]))))

        acf_true = _normalized_autocorr(y_true, max_lag=acf_max_lag)
        acf_pred = _normalized_autocorr(y_pred, max_lag=acf_max_lag)
        n = min(acf_true.size, acf_pred.size)
        if n > 0:
            acf_mae_vals.append(float(np.mean(np.abs(acf_true[:n] - acf_pred[:n]))))

        skew_true_vals.append(_moment_skewness(y_true))
        skew_pred_vals.append(_moment_skewness(y_pred))
        kurt_true_vals.append(_moment_kurtosis(y_true))
        kurt_pred_vals.append(_moment_kurtosis(y_pred))

    mean_skew_true = _safe_mean([v for v in skew_true_vals if np.isfinite(v)])
    mean_skew_pred = _safe_mean([v for v in skew_pred_vals if np.isfinite(v)])
    mean_kurt_true = _safe_mean([v for v in kurt_true_vals if np.isfinite(v)])
    mean_kurt_pred = _safe_mean([v for v in kurt_pred_vals if np.isfinite(v)])

    return {
        "mae": _safe_mean(mae_vals),
        "mse": _safe_mean(mse_vals),
        "rmse": _safe_mean(rmse_vals),
        "smape": _safe_mean(smape_vals),
        "pearson": _safe_mean(pearson_vals),
        "peak_quantile": float(peak_quantile),
        "peak_mae": _safe_mean(peak_mae_vals),
        "peak_rmse": _safe_mean(peak_rmse_vals),
        "spectral_mae_db": _safe_mean(spectral_mae_vals),
        "acf_mae": _safe_mean(acf_mae_vals),
        "skew_true": mean_skew_true,
        "skew_pred": mean_skew_pred,
        "skew_diff": abs(mean_skew_pred - mean_skew_true) if np.isfinite(mean_skew_true) and np.isfinite(mean_skew_pred) else float("nan"),
        "kurt_true": mean_kurt_true,
        "kurt_pred": mean_kurt_pred,
        "kurt_diff": abs(mean_kurt_pred - mean_kurt_true) if np.isfinite(mean_kurt_true) and np.isfinite(mean_kurt_pred) else float("nan"),
        "num_points": int(valid_points),
    }


def metric(pred, true):
    metrics = compute_forecast_metrics(pred, true)
    return metrics["mae"], metrics["mse"], metrics["rmse"], MAPE(pred, true), MSPE(pred, true)

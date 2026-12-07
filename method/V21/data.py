from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


def _finite(value: object, default: float = float("nan")) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return result if math.isfinite(result) else default


def _row_value(row: Any, *names: str) -> float:
    for name in names:
        if name in row:
            value = _finite(row[name])
            if math.isfinite(value):
                return value
    return float("nan")


def metadata_vector(source: Dataset, group_id: int, history_end: int) -> np.ndarray:
    frames = getattr(source, "data_meta", None)
    if not frames or group_id >= len(frames) or len(frames[group_id]) == 0:
        return np.zeros(14, dtype=np.float32)
    frame = frames[group_id]
    row = frame.iloc[min(max(history_end - 1, 0), len(frame) - 1)]
    values = np.asarray(
        [
            _row_value(row, "range_m") / 5000.0,
            _row_value(row, "sea_state", "sea_state_code", "sea_state_proxy_score") / 5.0,
            _row_value(row, "wind_speed", "Wind_speed") / 30.0,
            _row_value(row, "hs", "HS") / 5.0,
            _row_value(row, "polarization_code"),
            _row_value(row, "azimuth_deg") / 180.0,
            _row_value(row, "elevation_deg") / 90.0,
        ],
        dtype=np.float32,
    )
    missing = (~np.isfinite(values)).astype(np.float32)
    return np.concatenate([np.nan_to_num(values), missing]).astype(np.float32)


def feature_scaler_affines(source: Dataset) -> np.ndarray:
    """Return provider_value = physical_value * scale + offset for every provider feature."""
    state = source.get_scaler_state() if hasattr(source, "get_scaler_state") else {}
    feature_cols = list(getattr(source, "feature_cols", []))
    feature_count = len(feature_cols)
    if feature_count < 3:
        raise ValueError("V15 requires a multivariate provider containing I, Q, and amplitude")
    if not bool(state.get("scale", False)):
        return np.stack([np.ones(feature_count), np.zeros(feature_count)], axis=1).astype(np.float32)
    attrs = dict(state.get("attrs", {}))
    kind = str(state.get("scaler_type", "")).lower()

    def vector(name: str, default: float) -> np.ndarray:
        value = np.asarray(attrs.get(name, np.full(feature_count, default)), dtype=np.float64).reshape(-1)
        if value.size == 1:
            value = np.repeat(value, feature_count)
        if value.size != feature_count:
            raise ValueError(f"scaler attribute {name} has {value.size} values for {feature_count} features")
        return value

    if kind == "minmax":
        scale, offset = vector("scale_", 1.0), vector("min_", 0.0)
    elif kind in {"standard", "zscore"}:
        deviation = np.maximum(vector("scale_", 1.0), 1e-12)
        scale, offset = 1.0 / deviation, -vector("mean_", 0.0) / deviation
    else:
        raise ValueError(f"unsupported provider scaler: {kind}")
    if not np.isfinite(scale).all() or not np.isfinite(offset).all() or np.any(np.abs(scale) < 1e-12):
        raise ValueError("invalid feature scaler affine transform")
    return np.stack([scale, offset], axis=1).astype(np.float32)


class ProviderAdapter(Dataset):
    """Expose only historical I/Q/amplitude, metadata, and the future amplitude target."""

    def __init__(self, source: Dataset) -> None:
        self.source = source
        self.seq_len = int(getattr(source, "seq_len"))
        self.label_len = int(getattr(source, "label_len"))
        self.pred_len = int(getattr(source, "pred_len"))
        self.feature_cols = list(getattr(source, "feature_cols", []))
        required = ("t1_real", "t1_imag", "amplitude")
        missing = [name for name in required if name not in self.feature_cols]
        if missing:
            raise ValueError(f"V15 provider is missing physical features: {missing}")
        self.physical_indices = np.asarray([self.feature_cols.index(name) for name in required], dtype=np.int64)
        self.index_map = list(getattr(source, "index_map"))
        self.affines = feature_scaler_affines(source)[self.physical_indices]
        if len(self.index_map) != len(source):
            raise ValueError("provider index_map does not match dataset length")

    def __len__(self) -> int:
        return len(self.source)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        seq_x, seq_y, seq_x_mark, seq_y_mark = self.source[index]
        group, start = self.index_map[index]
        x = np.asarray(seq_x, dtype=np.float32)
        y = np.asarray(seq_y, dtype=np.float32)
        if x.shape[0] != self.seq_len or y.shape[0] != self.label_len + self.pred_len:
            raise ValueError("provider returned unexpected sequence lengths")
        history_end = int(start) + self.seq_len
        return {
            "x": torch.from_numpy(x[:, self.physical_indices].copy()),
            "y": torch.from_numpy(y[-self.pred_len :, 0].copy()),
            "x_mark": torch.from_numpy(np.asarray(seq_x_mark, dtype=np.float32).copy()),
            "y_mark": torch.from_numpy(np.asarray(seq_y_mark, dtype=np.float32).copy()),
            "meta": torch.from_numpy(metadata_vector(self.source, int(group), history_end)),
            "feature_affines": torch.from_numpy(self.affines.copy()),
            "group": torch.tensor(int(group), dtype=torch.long),
            "target_start": torch.tensor(history_end, dtype=torch.long),
            "sample_index": torch.tensor(int(index), dtype=torch.long),
        }

    def describe(self) -> Dict[str, object]:
        state = self.source.get_scaler_state() if hasattr(self.source, "get_scaler_state") else {}
        return {
            "provider_class": self.source.__class__.__name__,
            "samples": len(self),
            "groups": len(getattr(self.source, "data_x", [])),
            "seq_len": self.seq_len,
            "label_len": self.label_len,
            "pred_len": self.pred_len,
            "provider_feature_cols": self.feature_cols,
            "model_input_cols": ["t1_real", "t1_imag", "amplitude"],
            "future_iq_available_in_v15_batch": False,
            "supervision": "future amplitude only",
            "scaler_type": state.get("scaler_type"),
            "physical_feature_affines": self.affines.tolist(),
        }


@dataclass
class ProviderSplit:
    dataset: Dataset
    loader: DataLoader


def adapted_loader(split: ProviderSplit, batch_size: int, seed: int, train: bool) -> tuple[ProviderAdapter, DataLoader]:
    dataset = ProviderAdapter(split.dataset)
    generator = torch.Generator().manual_seed(int(seed))
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=train,
        drop_last=train,
        num_workers=split.loader.num_workers,
        pin_memory=bool(split.loader.pin_memory),
        generator=generator if train else None,
    )
    return dataset, loader

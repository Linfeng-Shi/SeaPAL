import os

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from torch.utils.data import Dataset


class Dataset_IPIX(Dataset):
    """
    IPIX sea-clutter dataset with fixed feature presets.

    The loader keeps the validated IPIX flow: CSV loading, optional range-bin
    filtering, chronological train/val/test splits, train-only scaler fitting,
    causal rolling/diff/lag history features, and the standard Time-LLM
    DataLoader output tuple.
    """

    FEATURE_PRESETS = {
        "iq5_clean": [
            "t1_real",
            "t1_imag",
            "amplitude",
            "power_spectrum",
            "phase",
        ],
        "iq_history": [
            "t1_real",
            "t1_imag",
            "amplitude",
            "power_spectrum",
            "power_db",
            "phase",
            "input_roll_mean",
            "input_roll_std",
            "input_roll_skew",
            "input_roll_kurt",
            "input_diff_1",
            "input_abs_diff_1",
            "input_lag_1",
            "input_lag_2",
            "input_lag_3",
            "input_lag_5",
            "input_lag_10",
            "input_lag_20",
        ],
        "compact": [
            "amplitude",
            "power_db",
            "phase",
            "input_roll_mean",
            "input_roll_std",
            "input_diff_1",
            "input_abs_diff_1",
        ],
    }

    BASE_CSV_COLUMNS = [
        "Times",
        "source_file",
        "sweep_index",
        "range_bin",
        "range_m",
        "sea_state_proxy_score",
        "sea_state_code",
        "azimuth_deg",
        "elevation_deg",
        "anomaly_mask",
        "anomaly_component_id",
        "target_prior_level",
        "target_mask",
        "target_component_id",
        "remove_mask",
        "interp_flag",
        "t1_real",
        "t1_imag",
        "amplitude",
        "power_spectrum",
        "power_db",
        "phase",
    ]

    ROLL_FEATURE_PREFIXES = (
        "input_roll_",
        "input_diff_",
        "input_abs_diff_",
        "input_lag_",
    )

    def __init__(
        self,
        root_path,
        flag="train",
        size=None,
        features="MS",
        data_path="csv_vv_ipix_clean/19931107_135603_starea_vv_clean.csv",
        target="amplitude",
        scale=True,
        timeenc=0,
        freq="h",
        percent=100,
        seasonal_patterns=None,
        ipix_feature_set="iq_history",
        ipix_train_ratio=0.7,
        ipix_val_ratio=0.15,
        ipix_sequence_mode="range_bin",
        ipix_split_mode="time",
        ipix_split_seed=2026,
        ipix_split_context="independent",
        ipix_roll_window=16,
        ipix_lag_list="1,2,3,5,10,20",
        ipix_range_bins="",
        scaler_type="standard",
        train_stride=1,
        output_dim=None,
        predict_stride=1,
        shared_scaler_state=None,
    ):
        del timeenc, freq, seasonal_patterns, output_dim

        if size is None:
            self.seq_len = 96
            self.label_len = 48
            self.pred_len = 96
        else:
            self.seq_len = int(size[0])
            self.label_len = int(size[1])
            self.pred_len = int(size[2])

        assert flag in ["train", "val", "test"]
        self.set_type = {"train": 0, "val": 1, "test": 2}[flag]
        self.features = str(features).strip().upper()
        self.target = str(target).strip()
        self.scale = bool(scale)
        self.percent = int(percent)
        self.root_path = root_path
        self.data_path = data_path
        self.ipix_feature_set = str(ipix_feature_set).strip().lower()
        self.ipix_train_ratio = float(ipix_train_ratio)
        self.ipix_val_ratio = float(ipix_val_ratio)
        self.ipix_sequence_mode = str(ipix_sequence_mode).strip().lower()
        self.ipix_split_mode = str(ipix_split_mode).strip().lower()
        self.ipix_split_seed = int(ipix_split_seed)
        self.ipix_split_context = str(ipix_split_context).strip().lower()
        self.ipix_roll_window = max(2, int(ipix_roll_window))
        self.ipix_lag_list = self._parse_positive_int_list(ipix_lag_list, default=[1, 2, 3, 5, 10, 20])
        self.ipix_range_bins = self._parse_positive_int_list(ipix_range_bins, default=[])
        self.scaler_type = str(scaler_type).strip().lower()
        self.train_stride = max(1, int(train_stride))
        self.predict_stride = max(1, int(predict_stride))
        self.shared_scaler_state = shared_scaler_state

        if self.features not in {"S", "M", "MS"}:
            raise ValueError("features must be one of: S, M, MS.")
        if self.ipix_feature_set not in self.FEATURE_PRESETS:
            valid = ", ".join(sorted(self.FEATURE_PRESETS))
            raise ValueError(f"Unsupported ipix_feature_set={self.ipix_feature_set!r}. Supported presets: {valid}.")
        if self.ipix_sequence_mode not in {"range_bin", "flat"}:
            raise ValueError("ipix_sequence_mode must be either 'range_bin' or 'flat'.")
        if self.ipix_split_mode not in {"time", "range_bin", "source_file", "all"}:
            raise ValueError("ipix_split_mode must be one of: time, range_bin, source_file, all.")
        if self.ipix_split_context not in {"independent", "overlap"}:
            raise ValueError("ipix_split_context must be either 'independent' or 'overlap'.")
        if not (0.0 < self.ipix_train_ratio < 1.0):
            raise ValueError("ipix_train_ratio must be in (0, 1).")
        if not (0.0 <= self.ipix_val_ratio < 1.0):
            raise ValueError("ipix_val_ratio must be in [0, 1).")
        if self.ipix_train_ratio + self.ipix_val_ratio > 1.0 + 1e-8:
            raise ValueError("ipix_train_ratio + ipix_val_ratio must be <= 1.")
        if self.scaler_type not in {"standard", "zscore", "minmax"}:
            raise ValueError("scaler_type must be one of: standard, zscore, minmax.")

        self.__read_data__()
        self.enc_in = self.data_x[0].shape[-1] if self.data_x else 0
        self.index_map = []
        index_stride = self.train_stride if self.set_type == 0 else self.predict_stride
        for group_id, data in enumerate(self.data_x):
            total = len(data) - self.seq_len - self.pred_len + 1
            for start in range(0, max(0, total), index_stride):
                self.index_map.append((group_id, start))

    @staticmethod
    def _parse_positive_int_list(text, default):
        if text is None or str(text).strip() == "":
            return list(default)
        raw_items = text if isinstance(text, (list, tuple)) else str(text).split(",")
        values = []
        for item in raw_items:
            try:
                value = int(str(item).strip())
            except ValueError:
                continue
            if value >= 0 and value not in values:
                values.append(value)
        return values or list(default)

    def _split_counts(self, n):
        n = int(n)
        if n <= 0:
            return 0, 0, 0
        num_train = max(1, min(int(n * self.ipix_train_ratio), n))
        remaining = n - num_train
        if self.ipix_train_ratio + self.ipix_val_ratio >= 1.0 - 1e-8:
            num_val = remaining
        else:
            num_val = max(0, min(int(n * self.ipix_val_ratio), remaining))
            if self.ipix_val_ratio > 0.0 and num_val == 0 and remaining > 1:
                num_val = 1
        num_test = max(0, n - num_train - num_val)
        return num_train, num_val, num_test

    def _split_entities(self, values):
        values = list(values)
        if not values:
            return set(), set(), set()
        rng = np.random.default_rng(self.ipix_split_seed)
        order = list(rng.permutation(len(values)))
        shuffled = [values[idx] for idx in order]
        num_train, num_val, _ = self._split_counts(len(shuffled))
        train_values = set(shuffled[:num_train])
        val_values = set(shuffled[num_train:num_train + num_val])
        test_values = set(shuffled[num_train + num_val:])
        return train_values, val_values, test_values

    def _make_scaler(self):
        return MinMaxScaler() if self.scaler_type == "minmax" else StandardScaler()

    def get_scaler_state(self):
        attrs = {}
        for name in [
            "mean_",
            "scale_",
            "var_",
            "n_features_in_",
            "n_samples_seen_",
            "data_min_",
            "data_max_",
            "data_range_",
            "min_",
        ]:
            if hasattr(self.scaler, name):
                value = getattr(self.scaler, name)
                if isinstance(value, np.ndarray):
                    attrs[name] = value.tolist()
                elif hasattr(value, "item"):
                    attrs[name] = value.item()
                else:
                    attrs[name] = value
        return {
            "dataset": "IPIX",
            "scaler_type": self.scaler_type,
            "scale": self.scale,
            "feature_cols": list(self.feature_cols),
            "output_cols": list(self.output_cols),
            "target": self.target,
            "target_idx": self.target_idx,
            "output_indices": list(self.output_indices),
            "target_mean": self.target_mean,
            "target_std": self.target_std,
            "attrs": attrs,
        }

    def _restore_scaler_state(self, state):
        if not state:
            return False
        state_feature_cols = list(state.get("feature_cols", []))
        if state_feature_cols and state_feature_cols != list(self.feature_cols):
            raise ValueError(
                "Shared scaler feature columns do not match IPIX loader columns: "
                f"state={state_feature_cols}, loader={self.feature_cols}."
            )
        self.scaler_type = str(state.get("scaler_type", self.scaler_type)).strip().lower()
        self.scaler = self._make_scaler()
        for name, value in dict(state.get("attrs", {})).items():
            if isinstance(value, list):
                setattr(self.scaler, name, np.asarray(value, dtype=np.float64))
            else:
                setattr(self.scaler, name, value)
        self.target_mean = float(state.get("target_mean", self.target_mean))
        self.target_std = float(state.get("target_std", self.target_std))
        return True

    def _preset_features(self):
        return list(self.FEATURE_PRESETS[self.ipix_feature_set])

    def _requested_csv_columns(self):
        requested = set(self.BASE_CSV_COLUMNS)
        requested.add(self.target)
        requested.update(col for col in self._preset_features() if not col.startswith(self.ROLL_FEATURE_PREFIXES))
        return requested

    def _resolve_csv_paths(self):
        data_location = os.path.join(self.root_path, self.data_path)
        if os.path.isdir(data_location):
            csv_paths = [
                os.path.join(data_location, name)
                for name in sorted(os.listdir(data_location))
                if name.lower().endswith(".csv") and not name.startswith("_")
            ]
        else:
            csv_paths = [data_location]
        if not csv_paths:
            raise FileNotFoundError(f"No IPIX CSV files were found in: {data_location}")
        return csv_paths

    def _load_ipix_dataframe(self):
        frames = []
        requested = self._requested_csv_columns()
        for csv_path in self._resolve_csv_paths():
            header_cols = list(pd.read_csv(csv_path, nrows=0).columns)
            usecols = [col for col in header_cols if col in requested]
            frame = pd.read_csv(csv_path, usecols=usecols)
            frame.columns = [str(col).strip() for col in frame.columns]
            if "source_file" not in frame.columns:
                frame["source_file"] = os.path.splitext(os.path.basename(csv_path))[0]
            frames.append(frame)
        return pd.concat(frames, axis=0, ignore_index=True)

    def _build_history_features(self, df_raw, group_keys):
        if not any(col.startswith(self.ROLL_FEATURE_PREFIXES) for col in self._preset_features()):
            return df_raw

        preset_lags = [
            int(col.rsplit("_", 1)[-1])
            for col in self._preset_features()
            if col.startswith("input_lag_") and col.rsplit("_", 1)[-1].isdigit()
        ]
        required_lags = sorted(set(self.ipix_lag_list) | set(preset_lags))
        engineered_groups = []
        for _, group in df_raw.groupby(group_keys, sort=False):
            group = group.copy()
            base = pd.to_numeric(group[self.target], errors="coerce")
            group["input_roll_mean"] = base.rolling(self.ipix_roll_window, min_periods=1).mean()
            group["input_roll_std"] = base.rolling(self.ipix_roll_window, min_periods=2).std().fillna(0.0)
            group["input_roll_skew"] = base.rolling(self.ipix_roll_window, min_periods=3).skew().fillna(0.0)
            group["input_roll_kurt"] = base.rolling(self.ipix_roll_window, min_periods=4).kurt().fillna(0.0)
            group["input_diff_1"] = base.diff(1).fillna(0.0)
            group["input_abs_diff_1"] = group["input_diff_1"].abs()
            for lag in required_lags:
                group[f"input_lag_{lag}"] = base.shift(lag)
            engineered_groups.append(group)
        return pd.concat(engineered_groups, axis=0, ignore_index=True)

    def _select_columns(self):
        preset_features = self._preset_features()
        if self.features == "S":
            feature_cols = [self.target]
            output_cols = [self.target]
        elif self.features == "MS":
            feature_cols = preset_features
            output_cols = [self.target]
        else:
            feature_cols = preset_features
            output_cols = preset_features
        return feature_cols, output_cols

    @staticmethod
    def _build_time_marks(group, border1, border2):
        length = max(int(border2) - int(border1), 0)
        if length <= 0:
            return np.zeros((0, 4), dtype=np.float32)

        if "sweep_index" in group.columns:
            raw_step = pd.to_numeric(group["sweep_index"].iloc[border1:border2], errors="coerce").to_numpy(dtype=np.float64)
        else:
            raw_step = np.arange(border1, border2, dtype=np.float64)

        if not np.isfinite(raw_step).all():
            fallback = np.arange(border1, border2, dtype=np.float64)
            raw_step = np.where(np.isfinite(raw_step), raw_step, fallback)

        group_len = max(len(group) - 1, 1)
        position = np.arange(border1, border2, dtype=np.float64) / float(group_len)

        step_min = float(np.nanmin(raw_step)) if raw_step.size else 0.0
        step_max = float(np.nanmax(raw_step)) if raw_step.size else step_min
        denom = max(step_max - step_min, 1.0)
        step_norm = (raw_step - step_min) / denom

        phase = 2.0 * np.pi * position
        marks = np.stack([
            position,
            np.sin(phase),
            np.cos(phase),
            step_norm,
        ], axis=1)
        return marks.astype(np.float32)

    def __read_data__(self):
        self.scaler = self._make_scaler()
        self.target_mean = 0.0
        self.target_std = 1.0

        df_raw = self._load_ipix_dataframe()
        df_raw.columns = [str(col).strip() for col in df_raw.columns]

        if self.target == "OT" and "amplitude" in df_raw.columns:
            self.target = "amplitude"
        if self.target not in df_raw.columns:
            raise ValueError(f"Target column {self.target!r} was not found in the IPIX CSV data.")

        if self.ipix_range_bins and "range_bin" in df_raw.columns:
            range_values = pd.to_numeric(df_raw["range_bin"], errors="coerce").astype("Int64")
            df_raw = df_raw[range_values.isin(self.ipix_range_bins)].reset_index(drop=True)
            if df_raw.empty:
                raise ValueError(f"No IPIX rows matched ipix_range_bins={self.ipix_range_bins}.")

        non_numeric_cols = {"Times", "source_file"}
        for col in df_raw.columns:
            if col not in non_numeric_cols:
                df_raw[col] = pd.to_numeric(df_raw[col], errors="coerce")

        sort_cols = ["source_file"]
        if self.ipix_sequence_mode == "range_bin" and "range_bin" in df_raw.columns:
            sort_cols.append("range_bin")
        if "sweep_index" in df_raw.columns:
            sort_cols.append("sweep_index")
        elif "Times" in df_raw.columns:
            sort_cols.append("Times")
        df_raw = df_raw.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)

        group_keys = (
            ["source_file", "range_bin"]
            if self.ipix_sequence_mode == "range_bin" and "range_bin" in df_raw.columns
            else ["source_file"]
        )
        df_all = self._build_history_features(df_raw, group_keys)

        self.feature_cols, self.output_cols = self._select_columns()
        missing = [col for col in self.feature_cols if col not in df_all.columns]
        if missing:
            raise ValueError(
                f"IPIX preset {self.ipix_feature_set!r} requires missing columns: {missing}. "
                f"Available columns: {list(df_all.columns)}"
            )
        if self.target not in self.feature_cols:
            raise ValueError(f"Target {self.target!r} must be included in feature columns for IPIX {self.features} mode.")

        self.target_idx = self.feature_cols.index(self.target)
        self.output_indices = [self.feature_cols.index(col) for col in self.output_cols]
        self.output_dim = len(self.output_indices)

        df_all[self.feature_cols] = df_all[self.feature_cols].replace([np.inf, -np.inf], np.nan)
        df_all[self.feature_cols] = df_all[self.feature_cols].ffill().bfill().fillna(0.0)

        grouped_items = []
        for _, group in df_all.groupby(group_keys, sort=False):
            group = group.reset_index(drop=True)
            group_values = group[self.feature_cols].values.astype(np.float32)
            grouped_items.append((group, group_values))

        if not grouped_items:
            raise ValueError("IPIX loader found no usable sequence groups after filtering.")

        train_values = []
        prepared_groups = []

        if self.ipix_split_mode == "time":
            for group, group_values in grouped_items:
                n = len(group_values)
                num_train, num_val, _ = self._split_counts(n)
                train_values.append(group_values[:num_train])
                prepared_groups.append(
                    {
                        "group": group,
                        "values": group_values,
                        "num_train": num_train,
                        "num_val": num_val,
                    }
                )
        elif self.ipix_split_mode == "all":
            for group, group_values in grouped_items:
                train_values.append(group_values)
                prepared_groups.append(
                    {
                        "group": group,
                        "values": group_values,
                        "border1": 0,
                        "border2": len(group_values),
                    }
                )
        else:
            split_column = {"range_bin": "range_bin", "source_file": "source_file"}[self.ipix_split_mode]
            if split_column not in df_all.columns:
                raise ValueError(f"ipix_split_mode={self.ipix_split_mode!r} requires column {split_column!r}.")
            raw_values = df_all[split_column].dropna().drop_duplicates().tolist()
            if split_column != "source_file":
                raw_values = sorted(raw_values)
            else:
                raw_values = sorted(raw_values, key=lambda item: str(item))
            train_entities, val_entities, test_entities = self._split_entities(raw_values)
            selected_entities = [train_entities, val_entities, test_entities][self.set_type]
            for group, group_values in grouped_items:
                entity_value = group[split_column].iloc[0]
                if entity_value in train_entities:
                    train_values.append(group_values)
                if entity_value not in selected_entities:
                    continue
                border2 = len(group_values)
                if self.set_type == 0:
                    available = max(border2 - self.seq_len, 0)
                    if available > 0:
                        border2 = self.seq_len + available * self.percent // 100
                prepared_groups.append(
                    {
                        "group": group,
                        "values": group_values,
                        "border1": 0,
                        "border2": border2,
                    }
                )

        if train_values:
            train_concat = np.concatenate(train_values, axis=0)
        else:
            train_concat = np.empty((0, len(self.feature_cols)), dtype=np.float32)
        if train_concat.size > 0:
            self.target_mean = float(np.mean(train_concat[:, self.target_idx]))
            self.target_std = float(max(np.std(train_concat[:, self.target_idx]), 1e-8))
        if self.scale:
            if not self._restore_scaler_state(self.shared_scaler_state):
                if train_concat.size == 0:
                    raise ValueError("Cannot fit IPIX scaler because the training split is empty.")
                self.scaler.fit(train_concat)
                if self.scaler_type == "minmax":
                    self.target_mean = float(np.mean(train_concat[:, self.target_idx]))
                    self.target_std = float(max(np.std(train_concat[:, self.target_idx]), 1e-8))
                else:
                    self.target_mean = float(self.scaler.mean_[self.target_idx])
                    self.target_std = float(self.scaler.scale_[self.target_idx])

        self.data_x = []
        self.data_y = []
        self.data_stamp = []
        self.data_meta = []
        meta_cols = [
            col for col in [
                "Times",
                "source_file",
                "sweep_index",
                "range_bin",
                "range_m",
                "sea_state_proxy_score",
                "sea_state_code",
                "azimuth_deg",
                "elevation_deg",
                "anomaly_mask",
                "target_prior_level",
                "target_mask",
                "remove_mask",
                "interp_flag",
            ]
            if col in df_all.columns
        ]

        for group_id, item in enumerate(prepared_groups):
            group = item["group"]
            group_values = item["values"]
            n = len(group_values)
            if self.ipix_split_mode == "time":
                num_train = item["num_train"]
                num_val = item["num_val"]
                val_start = num_train
                test_start = num_train + num_val
                if self.ipix_split_context == "overlap":
                    border1s = [0, max(0, val_start - self.seq_len), max(0, test_start - self.seq_len)]
                else:
                    border1s = [0, val_start, test_start]
                border2s = [num_train, num_train + num_val, n]
                border1 = border1s[self.set_type]
                border2 = border2s[self.set_type]
                if self.set_type == 0:
                    available = max(border2 - border1 - self.seq_len, 0)
                    if available > 0:
                        border2 = border1 + self.seq_len + available * self.percent // 100
            else:
                border1 = int(item["border1"])
                border2 = int(item["border2"])

            data = self.scaler.transform(group_values) if self.scale else group_values
            split_x = data[border1:border2]
            self.data_x.append(split_x)
            self.data_y.append(split_x[:, self.output_indices])
            self.data_stamp.append(self._build_time_marks(group, border1, border2))

            if meta_cols:
                meta = group[meta_cols].iloc[border1:border2].copy().reset_index(drop=True)
            else:
                meta = pd.DataFrame(index=np.arange(border2 - border1))
            meta.insert(0, "split_local_index", np.arange(border1, border2, dtype=np.int64))
            meta.insert(0, "sequence_group", group_id)
            self.data_meta.append(meta)

    def __getitem__(self, index):
        group_id, s_begin = self.index_map[index]
        s_end = s_begin + self.seq_len
        r_begin = s_end - self.label_len
        r_end = r_begin + self.label_len + self.pred_len

        seq_x = self.data_x[group_id][s_begin:s_end]
        seq_y = self.data_y[group_id][r_begin:r_end]
        seq_x_mark = self.data_stamp[group_id][s_begin:s_end]
        seq_y_mark = self.data_stamp[group_id][r_begin:r_end]
        return seq_x, seq_y, seq_x_mark, seq_y_mark

    def __len__(self):
        return len(self.index_map)

    def inverse_transform(self, data):
        if not self.scale:
            return data
        if hasattr(data, "shape") and len(data.shape) > 0:
            original_shape = data.shape
            if original_shape[-1] == len(self.output_indices):
                indices = np.asarray(self.output_indices, dtype=np.int64)
                if self.scaler_type == "minmax":
                    data_min = np.asarray(self.scaler.data_min_, dtype=np.float32)[indices]
                    data_range = np.asarray(self.scaler.data_range_, dtype=np.float32)[indices]
                    return data * data_range + data_min
                mean = np.asarray(self.scaler.mean_, dtype=np.float32)[indices]
                scale = np.asarray(self.scaler.scale_, dtype=np.float32)[indices]
                return data * scale + mean
            if original_shape[-1] == len(self.feature_cols):
                flat = data.reshape(-1, original_shape[-1])
                restored = self.scaler.inverse_transform(flat)
                return restored.reshape(original_shape)
        return self.scaler.inverse_transform(data)

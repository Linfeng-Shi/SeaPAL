"""Fair, label-isolated target-detection protocol for the cleaned IPIX data."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


CACHE_SCHEMA_VERSION = 2
REQUIRED_COLUMNS = (
    "sweep_index",
    "range_bin",
    "range_m",
    "sea_state_proxy_score",
    "sea_state_code",
    "azimuth_deg",
    "elevation_deg",
    "t1_real",
    "t1_imag",
    "amplitude_raw",
    "amplitude",
    "target_prior_level",
    "target_mask",
)


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def parse_float_list(text: str) -> tuple[float, ...]:
    values = tuple(float(item.strip()) for item in str(text).split(",") if item.strip())
    if not values or any(not (0.0 < value < 1.0) for value in values):
        raise ValueError("Pfa values must be a non-empty list with every value in (0, 1).")
    if len(set(values)) != len(values):
        raise ValueError("Pfa values must be unique.")
    return values


def parse_int_list(text: str) -> tuple[int, ...]:
    values = tuple(int(item.strip()) for item in str(text).split(",") if item.strip())
    if not values or min(values) < 0 or len(set(values)) != len(values):
        raise ValueError("Horizon indices must be a non-empty list of unique non-negative integers.")
    return values


def _source_signature(csv_paths: list[Path]) -> list[dict[str, object]]:
    return [
        {
            "name": path.name,
            "size": path.stat().st_size,
            "mtime_ns": path.stat().st_mtime_ns,
        }
        for path in csv_paths
    ]


def _prior_key(csv_path: Path) -> str:
    stem = csv_path.stem
    if not stem.endswith("_vv_clean"):
        raise ValueError(f"Unexpected IPIX clean CSV name: {csv_path.name}")
    return stem[: -len("_vv_clean")] + ".cdf"


def _validate_sequences(frame: pd.DataFrame, csv_path: Path) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    if frame[list(REQUIRED_COLUMNS)].isna().any().any():
        counts = frame[list(REQUIRED_COLUMNS)].isna().sum()
        raise ValueError(f"Non-finite required IPIX fields in {csv_path}: {counts[counts > 0].to_dict()}")
    if frame.duplicated(["sweep_index", "range_bin"]).any():
        raise ValueError(f"Duplicate (sweep_index, range_bin) rows in {csv_path}")
    frame = frame.sort_values(["range_bin", "sweep_index"], kind="mergesort").reset_index(drop=True)
    bins = np.sort(frame["range_bin"].unique().astype(np.int16, copy=False))
    counts = frame.groupby("range_bin", sort=True).size().reindex(bins, fill_value=0).to_numpy(dtype=np.int64)
    if np.any(counts <= 0):
        raise ValueError(f"An empty range-bin sequence was found in {csv_path}")
    offsets = np.concatenate([np.asarray([0], dtype=np.int64), np.cumsum(counts, dtype=np.int64)])
    for bin_index in range(bins.size):
        values = frame["sweep_index"].iloc[offsets[bin_index] : offsets[bin_index + 1]].to_numpy(dtype=np.int64)
        if values.size > 1 and np.any(np.diff(values) <= 0):
            raise ValueError(f"Non-increasing sweep sequence for range bin {bins[bin_index]} in {csv_path}")
    return bins, offsets, frame


def _build_one_cache(csv_path: Path, priors: dict[str, object], output_path: Path) -> dict[str, object]:
    header = list(pd.read_csv(csv_path, nrows=0).columns)
    missing = sorted(set(REQUIRED_COLUMNS) - set(header))
    if missing:
        raise ValueError(f"Missing required columns in {csv_path}: {missing}")
    dtype = {
        "sweep_index": np.int64,
        "range_bin": np.int16,
        "range_m": np.float32,
        "sea_state_proxy_score": np.float32,
        "sea_state_code": np.float32,
        "azimuth_deg": np.float32,
        "elevation_deg": np.float32,
        "t1_real": np.float32,
        "t1_imag": np.float32,
        "amplitude_raw": np.float32,
        "amplitude": np.float32,
        "target_prior_level": np.uint8,
        "target_mask": np.uint8,
    }
    frame = pd.read_csv(csv_path, usecols=list(REQUIRED_COLUMNS), dtype=dtype)
    bins, offsets, frame = _validate_sequences(frame, csv_path)
    sweeps = frame["sweep_index"].to_numpy(dtype=np.int64)
    clean = frame["amplitude"].to_numpy(dtype=np.float32)
    raw = frame["amplitude_raw"].to_numpy(dtype=np.float32)
    real = frame["t1_real"].to_numpy(dtype=np.float32)
    imag = frame["t1_imag"].to_numpy(dtype=np.float32)
    prior_values = frame["target_prior_level"].to_numpy(dtype=np.uint8)
    point_mask = frame["target_mask"].to_numpy(dtype=np.uint8)

    prior = dict(priors.get(_prior_key(csv_path), {}))
    primary_bins = np.asarray([int(value) - 1 for value in prior.get("primary_bins_1based", [])], dtype=np.int16)
    affected_bins = np.asarray([int(value) - 1 for value in prior.get("affected_bins_1based", [])], dtype=np.int16)
    if primary_bins.size == 0 or affected_bins.size == 0:
        raise ValueError(f"Official target-bin prior is missing for {csv_path.name}")
    if not set(primary_bins.tolist()).issubset(set(affected_bins.tolist())):
        raise ValueError(f"Primary target bins are not a subset of affected bins for {csv_path.name}")
    if not set(affected_bins.tolist()).issubset(set(bins.tolist())):
        raise ValueError(f"Official affected bins are outside the data grid for {csv_path.name}")

    prior_max = np.asarray(
        [np.max(prior_values[offsets[index] : offsets[index + 1]]) for index in range(bins.size)], dtype=np.uint8
    )
    observed_affected = set(bins[prior_max > 0].tolist())
    observed_primary = set(bins[prior_max > 1].tolist())
    if observed_affected != set(affected_bins.tolist()) or observed_primary != set(primary_bins.tolist()):
        raise ValueError(
            f"CSV target priors disagree with ipix_target_priors.json for {csv_path.name}: "
            f"affected csv/json={sorted(observed_affected)}/{affected_bins.tolist()}, "
            f"primary csv/json={sorted(observed_primary)}/{primary_bins.tolist()}"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(
            handle,
            sweeps=sweeps,
            bins=bins,
            offsets=offsets,
            clean=clean,
            raw=raw,
            real=real,
            imag=imag,
            range_m=frame["range_m"].to_numpy(dtype=np.float32),
            sea_state_proxy_score=frame["sea_state_proxy_score"].to_numpy(dtype=np.float32),
            sea_state_code=frame["sea_state_code"].to_numpy(dtype=np.float32),
            azimuth_deg=frame["azimuth_deg"].to_numpy(dtype=np.float32),
            elevation_deg=frame["elevation_deg"].to_numpy(dtype=np.float32),
            target_mask=point_mask,
            primary_bins=primary_bins,
            affected_bins=affected_bins,
        )
    os.replace(temporary, output_path)
    return {
        "source_csv": csv_path.name,
        "cache_file": output_path.name,
        "cache_sha256": sha256_file(output_path),
        "source_sha256": sha256_file(csv_path),
        "source_size": csv_path.stat().st_size,
        "source_mtime_ns": csv_path.stat().st_mtime_ns,
        "row_count": int(sweeps.size),
        "num_sweeps_min": int(np.min(np.diff(offsets))),
        "num_sweeps_max": int(np.max(np.diff(offsets))),
        "num_bins": int(bins.size),
        "primary_bins_0based": primary_bins.tolist(),
        "affected_bins_0based": affected_bins.tolist(),
        "clean_min": float(np.min(clean)),
        "clean_max": float(np.max(clean)),
        "target_mask_positive": int(np.count_nonzero(point_mask)),
        "real_min": float(np.min(real)),
        "real_max": float(np.max(real)),
        "imag_min": float(np.min(imag)),
        "imag_max": float(np.max(imag)),
    }


def prepare_ipix_cache(
    source_dir: Path,
    cache_dir: Path,
    rebuild: bool = False,
    verify_hashes: bool = True,
) -> dict[str, object]:
    source_dir = source_dir.resolve()
    cache_dir = cache_dir.resolve()
    csv_paths = sorted(source_dir.glob("*_clean.csv"))
    if not csv_paths:
        raise FileNotFoundError(f"No IPIX clean CSV files found in {source_dir}")
    prior_path = source_dir.parent / "ipix_target_priors.json"
    if not prior_path.exists():
        raise FileNotFoundError(f"Missing official IPIX target-bin prior table: {prior_path}")
    manifest_path = cache_dir / "cache_manifest.json"
    signature = _source_signature(csv_paths)
    if not rebuild and manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        cache_files_exist = all((cache_dir / item["cache_file"]).exists() for item in manifest.get("files", []))
        hashes_match = True
        if verify_hashes and cache_files_exist:
            expected_hashes = {str(item["source_csv"]): str(item["source_sha256"]) for item in manifest["files"]}
            hashes_match = all(sha256_file(path) == expected_hashes.get(path.name) for path in csv_paths)
            hashes_match = hashes_match and sha256_file(prior_path) == manifest.get("prior_sha256")
            hashes_match = hashes_match and all(
                sha256_file(cache_dir / str(item["cache_file"])) == item.get("cache_sha256")
                for item in manifest["files"]
            )
        if (
            manifest.get("schema_version") == CACHE_SCHEMA_VERSION
            and manifest.get("source_signature") == signature
            and cache_files_exist
            and hashes_match
        ):
            return manifest

    priors = json.loads(prior_path.read_text(encoding="utf-8"))
    records = []
    for index, csv_path in enumerate(csv_paths, start=1):
        output_path = cache_dir / f"{csv_path.stem}.npz"
        print(f"[cache] {index}/{len(csv_paths)} {csv_path.name}", flush=True)
        records.append(_build_one_cache(csv_path, priors, output_path))
    clean_min = min(float(record["clean_min"]) for record in records)
    clean_max = max(float(record["clean_max"]) for record in records)
    if not np.isfinite(clean_min) or not np.isfinite(clean_max) or clean_max <= clean_min:
        raise ValueError(f"Invalid global IPIX clean-amplitude range: {clean_min}, {clean_max}")
    manifest = {
        "schema_version": CACHE_SCHEMA_VERSION,
        "source_dir": str(source_dir),
        "source_signature": signature,
        "prior_file": str(prior_path.resolve()),
        "prior_sha256": sha256_file(prior_path),
        "required_columns": list(REQUIRED_COLUMNS),
        "scaler": {
            "type": "minmax",
            "fit_scope": "all cleaned IPIX amplitude values; raw CUT values are excluded",
            "data_min": clean_min,
            "data_max": clean_max,
            "data_range": clean_max - clean_min,
        },
        "physical_feature_scaler": {
            "columns": ["t1_real", "t1_imag", "amplitude"],
            "data_min": [
                min(float(record["real_min"]) for record in records),
                min(float(record["imag_min"]) for record in records),
                clean_min,
            ],
            "data_max": [
                max(float(record["real_max"]) for record in records),
                max(float(record["imag_max"]) for record in records),
                clean_max,
            ],
            "fit_scope": "all cleaned IPIX physical inputs; shared by every detector",
        },
        "files": records,
    }
    write_json(manifest_path, manifest)
    return manifest


def load_cache_file(cache_dir: Path, record: dict[str, object]) -> dict[str, np.ndarray]:
    path = cache_dir / str(record["cache_file"])
    with np.load(path, allow_pickle=False) as archive:
        return {name: archive[name] for name in archive.files}


def conformal_upper_threshold(calibration_scores: np.ndarray, alpha: float) -> tuple[float, int]:
    scores = np.asarray(calibration_scores, dtype=np.float64)
    scores = scores[np.isfinite(scores)]
    n = int(scores.size)
    if n == 0:
        raise ValueError("Cannot calibrate CFAR threshold from an empty score set.")
    rank = int(math.ceil((n + 1) * (1.0 - float(alpha))))
    if rank > n:
        return float("inf"), rank
    threshold = float(np.partition(scores, rank - 1)[rank - 1])
    return threshold, rank


def _rate_by_time(detections: np.ndarray, times: np.ndarray) -> np.ndarray:
    detections = np.asarray(detections, dtype=np.float64)
    times = np.asarray(times, dtype=np.int64)
    order = np.argsort(times, kind="mergesort")
    times = times[order]
    detections = detections[order]
    unique, first, counts = np.unique(times, return_index=True, return_counts=True)
    del unique
    sums = np.add.reduceat(detections, first)
    return sums / counts


def moving_block_bootstrap_ci(
    series: np.ndarray,
    repetitions: int,
    block_length: int,
    seed: int,
    confidence: float = 0.95,
) -> tuple[float, float]:
    values = np.asarray(series, dtype=np.float64)
    values = values[np.isfinite(values)]
    n = int(values.size)
    if n == 0:
        return float("nan"), float("nan")
    if repetitions <= 0:
        return float("nan"), float("nan")
    length = max(1, min(int(block_length), n))
    blocks_needed = int(math.ceil(n / length))
    rng = np.random.default_rng(int(seed))
    estimates = np.empty(int(repetitions), dtype=np.float64)
    offsets = np.arange(length, dtype=np.int64)
    for index in range(int(repetitions)):
        starts = rng.integers(0, n, size=blocks_needed, endpoint=False)
        sample_indices = ((starts[:, None] + offsets[None, :]) % n).reshape(-1)[:n]
        estimates[index] = float(np.mean(values[sample_indices]))
    tail = (1.0 - float(confidence)) / 2.0
    low, high = np.quantile(estimates, [tail, 1.0 - tail])
    return float(low), float(high)


def _safe_auc(h0_scores: np.ndarray, h1_scores: np.ndarray, max_fpr: float | None = None) -> float:
    h0 = np.asarray(h0_scores, dtype=np.float64)
    h1 = np.asarray(h1_scores, dtype=np.float64)
    h0 = h0[np.isfinite(h0)]
    h1 = h1[np.isfinite(h1)]
    if h0.size == 0 or h1.size == 0:
        return float("nan")
    labels = np.concatenate([np.zeros(h0.size, dtype=np.uint8), np.ones(h1.size, dtype=np.uint8)])
    values = np.concatenate([h0, h1])
    return float(roc_auc_score(labels, values, max_fpr=max_fpr))


def evaluate_file_scores(
    scores: np.ndarray,
    horizons: tuple[int, ...],
    bin_ids: np.ndarray,
    target_times: np.ndarray,
    bins: np.ndarray,
    primary_bins: np.ndarray,
    affected_bins: np.ndarray,
    calibration_cut: int,
    pfa_values: tuple[float, ...],
    bootstrap_repetitions: int,
    block_length: int,
    seed: int,
    calibration_flags: np.ndarray | None = None,
) -> list[dict[str, object]]:
    scores = np.asarray(scores)
    if not np.all(np.isfinite(scores)):
        count = int(np.size(scores) - np.count_nonzero(np.isfinite(scores)))
        raise ValueError(f"Detection scores contain {count} non-finite values; the model result is invalid.")
    bins_for_sample = bins[np.asarray(bin_ids, dtype=np.int64)]
    pure = ~np.isin(bins_for_sample, affected_bins)
    primary = np.isin(bins_for_sample, primary_bins)
    target_times = np.asarray(target_times, dtype=np.int64)
    if target_times.ndim == 1:
        target_times = np.broadcast_to(target_times[None, :], scores.shape)
    if target_times.shape != scores.shape:
        raise ValueError(f"target_times/scores shape mismatch: {target_times.shape} vs {scores.shape}")
    if calibration_flags is not None:
        calibration_flags = np.asarray(calibration_flags, dtype=bool)
        if calibration_flags.shape != scores.shape:
            raise ValueError(
                f"calibration_flags/scores shape mismatch: {calibration_flags.shape} vs {scores.shape}"
            )

    rows: list[dict[str, object]] = []
    for horizon_offset, horizon in enumerate(horizons):
        values = np.asarray(scores[horizon_offset], dtype=np.float64)
        horizon_times = target_times[horizon_offset]
        in_calibration = (
            calibration_flags[horizon_offset]
            if calibration_flags is not None
            else horizon_times < int(calibration_cut)
        )
        calibration = pure & in_calibration
        evaluation_h0 = pure & ~in_calibration
        evaluation_h1 = primary & ~in_calibration
        if not np.any(calibration) or not np.any(evaluation_h0) or not np.any(evaluation_h1):
            raise ValueError("A file has an empty calibration H0, evaluation H0, or official-primary H1 set.")
        cal_values = values[calibration]
        h0_values = values[evaluation_h0]
        h1_values = values[evaluation_h1]
        auc = _safe_auc(h0_values, h1_values)
        pauc = _safe_auc(h0_values, h1_values, max_fpr=0.01)
        for pfa_index, requested_pfa in enumerate(pfa_values):
            threshold, threshold_rank = conformal_upper_threshold(cal_values, requested_pfa)
            calibration_detections = cal_values > threshold
            h0_detections = h0_values > threshold
            h1_detections = h1_values > threshold
            h0_series = _rate_by_time(h0_detections, horizon_times[evaluation_h0])
            h1_series = _rate_by_time(h1_detections, horizon_times[evaluation_h1])
            pfa_low, pfa_high = moving_block_bootstrap_ci(
                h0_series, bootstrap_repetitions, block_length, seed + 1009 * horizon_offset + 37 * pfa_index
            )
            pd_low, pd_high = moving_block_bootstrap_ci(
                h1_series, bootstrap_repetitions, block_length, seed + 2003 * horizon_offset + 53 * pfa_index
            )
            rows.append(
                {
                    "horizon_index": int(horizon),
                    "horizon_step": int(horizon) + 1,
                    "requested_pfa": float(requested_pfa),
                    "threshold": threshold,
                    "threshold_rank": int(threshold_rank),
                    "calibration_count": int(cal_values.size),
                    "calibration_false_alarms": int(np.count_nonzero(calibration_detections)),
                    "calibration_pfa": float(np.mean(calibration_detections)),
                    "h0_count": int(h0_values.size),
                    "false_alarms": int(np.count_nonzero(h0_detections)),
                    "empirical_pfa": float(np.mean(h0_detections)),
                    "pfa_ci_low": pfa_low,
                    "pfa_ci_high": pfa_high,
                    "h1_count": int(h1_values.size),
                    "detections": int(np.count_nonzero(h1_detections)),
                    "pd": float(np.mean(h1_detections)),
                    "pd_ci_low": pd_low,
                    "pd_ci_high": pd_high,
                    "roc_auc": auc,
                    "partial_auc_fpr_0_01": pauc,
                }
            )
    return rows


def aggregate_file_metrics(
    file_rows: list[dict[str, object]], bootstrap_repetitions: int, seed: int
) -> list[dict[str, object]]:
    groups: dict[tuple[int, float], list[dict[str, object]]] = {}
    for row in file_rows:
        key = (int(row["horizon_index"]), float(row["requested_pfa"]))
        groups.setdefault(key, []).append(row)
    output: list[dict[str, object]] = []
    for group_index, ((horizon, requested_pfa), rows) in enumerate(sorted(groups.items())):
        pd_values = np.asarray([float(row["pd"]) for row in rows], dtype=np.float64)
        pfa_values = np.asarray([float(row["empirical_pfa"]) for row in rows], dtype=np.float64)
        rng = np.random.default_rng(seed + 7919 * group_index)
        if bootstrap_repetitions > 0:
            indices = rng.integers(0, len(rows), size=(bootstrap_repetitions, len(rows)), endpoint=False)
            pd_boot = np.mean(pd_values[indices], axis=1)
            pfa_boot = np.mean(pfa_values[indices], axis=1)
            pd_ci = np.quantile(pd_boot, [0.025, 0.975])
            pfa_ci = np.quantile(pfa_boot, [0.025, 0.975])
        else:
            pd_ci = pfa_ci = (float("nan"), float("nan"))
        h0_total = sum(int(row["h0_count"]) for row in rows)
        h1_total = sum(int(row["h1_count"]) for row in rows)
        auc_weights = np.asarray(
            [int(row["h0_count"]) + int(row["h1_count"]) for row in rows], dtype=np.float64
        )
        auc_values = np.asarray([float(row["roc_auc"]) for row in rows], dtype=np.float64)
        pauc_values = np.asarray(
            [float(row["partial_auc_fpr_0_01"]) for row in rows], dtype=np.float64
        )
        output.append(
            {
                "horizon_index": horizon,
                "horizon_step": horizon + 1,
                "requested_pfa": requested_pfa,
                "num_files": len(rows),
                "macro_pd": float(np.mean(pd_values)),
                "macro_pd_ci_low": float(pd_ci[0]),
                "macro_pd_ci_high": float(pd_ci[1]),
                "micro_pd": sum(int(row["detections"]) for row in rows) / max(h1_total, 1),
                "macro_empirical_pfa": float(np.mean(pfa_values)),
                "macro_pfa_ci_low": float(pfa_ci[0]),
                "macro_pfa_ci_high": float(pfa_ci[1]),
                "micro_empirical_pfa": sum(int(row["false_alarms"]) for row in rows) / max(h0_total, 1),
                "sample_weighted_roc_auc": float(np.average(auc_values, weights=auc_weights)),
                "sample_weighted_partial_auc_fpr_0_01": float(
                    np.average(pauc_values, weights=auc_weights)
                ),
                "macro_roc_auc": float(np.mean([float(row["roc_auc"]) for row in rows])),
                "macro_partial_auc_fpr_0_01": float(
                    np.mean([float(row["partial_auc_fpr_0_01"]) for row in rows])
                ),
                "h0_count": h0_total,
                "h1_count": h1_total,
            }
        )
    return output


def jsonable_args(namespace: object) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in vars(namespace).items():
        if key == "shared_scaler_state":
            result[key] = None if value is None else "<scaler-state-present>"
        elif isinstance(value, Path):
            result[key] = str(value)
        elif isinstance(value, (str, int, float, bool, type(None))):
            result[key] = value
        elif isinstance(value, (list, tuple)):
            result[key] = list(value)
        else:
            result[key] = str(value)
    return result


def add_identity(rows: Iterable[dict[str, object]], identity: dict[str, object]) -> list[dict[str, object]]:
    return [{**identity, **row} for row in rows]

from __future__ import annotations

import json
import os
from collections import defaultdict, deque
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULT_ROOT = PROJECT_ROOT / "paper" / "paper" / "v21_results"
FULL_DIR = RESULT_ROOT / "task5_h1_64_predictions"
ANALYSIS_DIR = RESULT_ROOT / "task5_h1_64_predictions_analysis_4096"
MODEL = "SeaPAL-Gated"


def _atomic_npz(path: Path, **arrays: np.ndarray) -> None:
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, **arrays)
    os.replace(temporary, path)


def _row_keys(values: np.ndarray, decimals: int) -> list[bytes]:
    flattened = np.asarray(values, dtype=np.float32).reshape(values.shape[0], -1)
    quantized = np.rint(flattened * float(10**decimals)).astype(np.int32)
    return [row.tobytes() for row in quantized]


def _match_rows(source: np.ndarray, reference: np.ndarray) -> tuple[np.ndarray, int]:
    for decimals in (6, 5, 4):
        lookup: dict[bytes, deque[int]] = defaultdict(deque)
        for index, key in enumerate(_row_keys(source, decimals)):
            lookup[key].append(index)
        matched: list[int] = []
        for key in _row_keys(reference, decimals):
            if not lookup[key]:
                break
            matched.append(lookup[key].popleft())
        if len(matched) == reference.shape[0]:
            indices = np.asarray(matched, dtype=np.int64)
            tolerance = 1.5 * 10 ** (-decimals)
            delta = float(np.max(np.abs(source[indices] - reference)))
            if delta <= tolerance:
                return indices, decimals
    raise RuntimeError(
        "Could not align archived Task-5 targets to every retained baseline target window"
    )


def _update_manifest(path: Path, decimals: int, source_count: int, target_count: int) -> None:
    rows = json.loads(path.read_text(encoding="utf-8"))
    for row in rows:
        if row.get("model") != MODEL:
            continue
        row["alignment"] = {
            "source_archived_points": source_count,
            "retained_baseline_points": target_count,
            "dropped_points": source_count - target_count,
            "matching_rule": f"full 64-point target signature rounded to {decimals} decimals",
            "matches_retained_baseline_targets": True,
        }
    temporary = path.with_suffix(".tmp.json")
    temporary.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def main() -> int:
    manifest_rows = json.loads((FULL_DIR / "manifest.json").read_text(encoding="utf-8"))
    manifest_row = next(row for row in manifest_rows if row.get("model") == MODEL)
    source_count = int(
        manifest_row.get("alignment", {}).get("source_archived_points", 0)
    )
    with np.load(FULL_DIR / f"{MODEL}.npz") as payload:
        prediction = np.asarray(payload["pred"], dtype=np.float32)
        target = np.asarray(payload["true"], dtype=np.float32)
    with np.load(FULL_DIR / "LSTM.npz") as payload:
        reference = np.asarray(payload["true"], dtype=np.float32)
    if target.shape == reference.shape and np.allclose(target, reference, rtol=0.0, atol=5e-6):
        indices, decimals = np.arange(reference.shape[0]), 6
    else:
        indices, decimals = _match_rows(target, reference)
        source_count = target.shape[0]
    if source_count <= 0:
        source_count = target.shape[0]
    aligned_prediction = prediction[indices]
    _atomic_npz(FULL_DIR / f"{MODEL}.npz", pred=aligned_prediction, true=reference)
    _update_manifest(FULL_DIR / "manifest.json", decimals, source_count, reference.shape[0])

    with np.load(ANALYSIS_DIR / "LSTM.npz") as payload:
        analysis_reference = np.asarray(payload["true"], dtype=np.float32)
    subset, analysis_decimals = _match_rows(reference, analysis_reference)
    analysis_prediction = aligned_prediction[subset]
    _atomic_npz(
        ANALYSIS_DIR / f"{MODEL}.npz",
        pred=analysis_prediction,
        true=analysis_reference,
    )
    _update_manifest(
        ANALYSIS_DIR / "manifest.json",
        analysis_decimals,
        source_count,
        analysis_reference.shape[0],
    )
    print(
        f"[aligned] {MODEL} source={source_count} retained={reference.shape[0]} "
        f"signature_decimals={decimals}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

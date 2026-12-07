from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable

import matplotlib

matplotlib.use("Agg")

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.special import xlogy
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.manifold import TSNE, trustworthiness
from sklearn.metrics import balanced_accuracy_score, r2_score, silhouette_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Subset

from .audit_result_compatibility import audit_run
from .config import ModelConfig
from .data import ProviderAdapter
from .experiments import build_experiment
from .model import AMPLITUDE_INDEX, SeaClutterV21
from .run_experiment import parser as experiment_parser


SEED = 2026
LAYER_INDICES = (0, 3, 7, 11)
STAGE_ORDER = (
    "numeric_state",
    "programmed_state",
    "gpt_layer_1",
    "gpt_layer_4",
    "gpt_layer_8",
    "gpt_layer_12",
    "concatenated_query_state",
    "forecast_coefficients",
)
STAGE_LABELS = (
    "Numeric\nstate",
    "Programmed\nstate",
    "GPT-2\nL1",
    "GPT-2\nL4",
    "GPT-2\nL8",
    "GPT-2\nL12",
    "Concatenated\nquery state",
    "Forecast\ncoefficients",
)
MODE_LABELS = ("Level", "Trend", r"$\tau=8$", r"$\tau=32$", r"$\tau=128$", r"$\tau=512$")
QUERY_LABELS = ("Q1", "Q2", "Q3", "Q4")


def _write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def _balanced_indices(dataset: ProviderAdapter, per_group: int) -> tuple[list[int], dict[int, int]]:
    members: dict[int, list[int]] = defaultdict(list)
    for index, (group, _start) in enumerate(dataset.index_map):
        members[int(group)].append(index)
    selected: list[int] = []
    counts: dict[int, int] = {}
    for group in sorted(members):
        group_indices = members[group]
        take = min(int(per_group), len(group_indices))
        positions = np.linspace(0, len(group_indices) - 1, take).round().astype(int)
        picked = [group_indices[position] for position in np.unique(positions)]
        selected.extend(picked)
        counts[group] = len(picked)
    return selected, counts


def _loader(dataset: ProviderAdapter, indices: Iterable[int], batch_size: int) -> DataLoader:
    return DataLoader(
        Subset(dataset, list(indices)),
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=0,
        pin_memory=True,
    )


def _family_pool(tokens: torch.Tensor, family_ids: torch.Tensor, query_count: int) -> torch.Tensor:
    state_tokens = tokens[:, :-query_count]
    state_families = family_ids[:-query_count]
    pooled = []
    for family in range(9):
        mask = state_families == family
        if not bool(mask.any()):
            raise RuntimeError(f"missing state-token family {family}")
        pooled.append(state_tokens[:, mask].mean(dim=1))
    return torch.cat(pooled, dim=-1)


@torch.no_grad()
def _extract(
    model: SeaClutterV21,
    loader: DataLoader,
    device: torch.device,
) -> dict[str, np.ndarray]:
    captures: Dict[str, torch.Tensor] = {}
    handles = []
    query_count = int(model.config.query_count)

    def capture(name: str):
        def hook(_module, _inputs, output):
            hidden = output[0] if isinstance(output, tuple) else output
            captures[name] = hidden[:, -query_count:].detach()

        return hook

    for index in LAYER_INDICES:
        handles.append(model.llm.backbone.h[index].register_forward_hook(capture(f"gpt_layer_{index + 1}")))

    collected: dict[str, list[np.ndarray]] = defaultdict(list)
    try:
        for cpu_batch in loader:
            batch = {name: value.to(device, non_blocking=True) for name, value in cpu_batch.items()}
            captures.clear()
            coordinates, physics, _channels, patches = model.physical_inputs(
                batch["x"], batch["feature_affines"]
            )
            numeric = model.llm._numeric_tokens(patches, physics, batch["meta"].float())
            programmed = model.llm.programmed_tokens(patches, physics, batch["meta"].float())
            output = model(batch["x"], batch["meta"].float(), batch["feature_affines"])
            family_ids = model.llm.family_ids.to(device)

            representations: dict[str, torch.Tensor] = {
                "numeric_state": _family_pool(numeric, family_ids, query_count),
                "programmed_state": _family_pool(programmed, family_ids, query_count),
                "concatenated_query_state": output["concatenated_query_state"],
                "forecast_coefficients": output["forecast_coefficients"],
            }
            for name, values in captures.items():
                representations[name] = values.mean(dim=1)
            for name in STAGE_ORDER:
                collected[name].append(representations[name].float().cpu().numpy())

            y = batch["y"].float()
            prediction = output["prediction_dataset"].float()
            history = batch["x"][:, :, AMPLITUDE_INDEX].float()
            scale = batch["feature_affines"][:, AMPLITUDE_INDEX, 0:1].float()
            offset = batch["feature_affines"][:, AMPLITUDE_INDEX, 1:2].float()
            target_raw = (y - offset) / scale.abs().clamp_min(1e-12)
            target_ratio = target_raw.clamp_min(1e-7) / output[
                "history_anchor_raw"
            ].float().clamp_min(1e-7)
            target_log = torch.log1p(target_ratio - 1.0)
            basis_mean = model.forecast_basis_mean[None].to(target_log)
            target_modes = torch.einsum(
                "bh,hk->bk", target_log - basis_mean, model.forecast_basis.to(target_log)
            ) / float(model.config.pred_len)

            collected["sample_index"].append(batch["sample_index"].cpu().numpy())
            collected["query_states"].append(output["query_states"].float().cpu().numpy())
            collected["group"].append(batch["group"].cpu().numpy())
            collected["target_start"].append(batch["target_start"].cpu().numpy())
            collected["history_mean"].append(history.mean(dim=1).cpu().numpy())
            collected["history_std"].append(history.std(dim=1, unbiased=False).cpu().numpy())
            collected["future_mean"].append(y.mean(dim=1).cpu().numpy())
            collected["future_std"].append(y.std(dim=1, unbiased=False).cpu().numpy())
            collected["sample_mse"].append((prediction - y).square().mean(dim=1).cpu().numpy())
            collected["target_modes"].append(target_modes.cpu().numpy())
            collected["prediction"].append(prediction.cpu().numpy())
            collected["target"].append(y.cpu().numpy())
    finally:
        for handle in handles:
            handle.remove()
    return {name: np.concatenate(values, axis=0) for name, values in collected.items()}


def _effective_rank(values: np.ndarray, maximum_rows: int = 512) -> tuple[float, int]:
    if values.shape[0] > maximum_rows:
        indices = np.linspace(0, values.shape[0] - 1, maximum_rows).round().astype(int)
        values = values[indices]
    centered = values.astype(np.float64) - values.mean(axis=0, keepdims=True)
    singular = np.linalg.svd(centered, compute_uv=False, full_matrices=False)
    energy = singular**2
    if energy.sum() <= 1e-20:
        return 0.0, 0
    probability = energy / energy.sum()
    probability = probability[probability > 0]
    rank = float(np.exp(-xlogy(probability, probability).sum()))
    upper = int(min(values.shape[0] - 1, values.shape[1]))
    return rank, upper


def _anisotropy(values: np.ndarray, maximum_rows: int = 512) -> float:
    if values.shape[0] > maximum_rows:
        indices = np.linspace(0, values.shape[0] - 1, maximum_rows).round().astype(int)
        values = values[indices]
    normalized = values / np.clip(np.linalg.norm(values, axis=1, keepdims=True), 1e-12, None)
    gram = normalized @ normalized.T
    mask = ~np.eye(len(values), dtype=bool)
    return float(gram[mask].mean())


def _center_gram(values: np.ndarray) -> np.ndarray:
    values = values.astype(np.float64)
    gram = values @ values.T
    row = gram.mean(axis=1, keepdims=True)
    return gram - row - row.T + gram.mean()


def _cka_matrix(representations: dict[str, np.ndarray], maximum_rows: int = 512) -> np.ndarray:
    count = len(next(iter(representations.values())))
    indices = np.linspace(0, count - 1, min(count, maximum_rows)).round().astype(int)
    grams = [_center_gram(representations[name][indices]) for name in STAGE_ORDER]
    result = np.zeros((len(grams), len(grams)), dtype=np.float64)
    for i, left in enumerate(grams):
        for j, right in enumerate(grams):
            denominator = np.linalg.norm(left) * np.linalg.norm(right)
            result[i, j] = float(np.sum(left * right) / max(denominator, 1e-20))
    return result


def _query_cka_matrix(query_states: np.ndarray, maximum_rows: int = 512) -> np.ndarray:
    if query_states.ndim != 3 or query_states.shape[1:] != (4, 160):
        raise RuntimeError(f"Unexpected projected query-state shape: {query_states.shape}")
    count = query_states.shape[0]
    indices = np.linspace(0, count - 1, min(count, maximum_rows)).round().astype(int)
    grams = [_center_gram(query_states[indices, query]) for query in range(4)]
    result = np.zeros((4, 4), dtype=np.float64)
    for row, left in enumerate(grams):
        for column, right in enumerate(grams):
            denominator = np.linalg.norm(left) * np.linalg.norm(right)
            result[row, column] = float(np.sum(left * right) / max(denominator, 1e-20))
    return result


def _query_contribution_share(model: SeaClutterV21, query_states: np.ndarray) -> np.ndarray:
    weights = (
        model.forecast_head.weight.detach().float().cpu().numpy().reshape(6, 4, 160)
    )
    contributions = np.einsum("nqd,cqd->nqc", query_states.astype(np.float64), weights)
    rms = np.sqrt(np.mean(np.square(contributions), axis=0)).T
    return rms / np.clip(rms.sum(axis=1, keepdims=True), 1e-12, None)


def _reduced_train_test(
    train: np.ndarray, test: np.ndarray, maximum_components: int = 64
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(train)
    test_scaled = scaler.transform(test)
    component_count = min(maximum_components, train_scaled.shape[0] - 1, train_scaled.shape[1])
    if component_count < train_scaled.shape[1]:
        pca = PCA(n_components=component_count, svd_solver="randomized", random_state=SEED)
        train_reduced = pca.fit_transform(train_scaled)
        test_reduced = pca.transform(test_scaled)
        explained = float(pca.explained_variance_ratio_.sum())
    else:
        train_reduced, test_reduced = train_scaled, test_scaled
        explained = 1.0
    return train_reduced, test_reduced, {
        "components": int(component_count),
        "explained_variance_ratio": explained,
    }


def _group_bootstrap_r2(
    truth: np.ndarray,
    prediction: np.ndarray,
    groups: np.ndarray,
    repeats: int = 1000,
) -> tuple[float, float]:
    # Statistical group bootstrap for uncertainty, not synthetic-data generation.
    rng = np.random.RandomState(SEED)
    unique = np.unique(groups)
    scores = []
    group_rows = {group: np.flatnonzero(groups == group) for group in unique}
    for _ in range(repeats):
        sampled = unique[rng.randint(0, len(unique), size=len(unique))]
        rows = np.concatenate([group_rows[group] for group in sampled])
        if np.var(truth[rows]) > 1e-20:
            scores.append(r2_score(truth[rows], prediction[rows]))
    return float(np.quantile(scores, 0.025)), float(np.quantile(scores, 0.975))


def _probe_analysis(
    validation: dict[str, np.ndarray],
    test: dict[str, np.ndarray],
) -> tuple[dict[str, object], dict[str, tuple[np.ndarray, np.ndarray]]]:
    targets = {
        "history_mean": (validation["history_mean"], test["history_mean"]),
        "future_mean": (validation["future_mean"], test["future_mean"]),
        "future_std": (validation["future_std"], test["future_std"]),
        "log_sample_mse": (
            xlogy(np.ones_like(validation["sample_mse"]), np.clip(validation["sample_mse"], 1e-12, None)) / 2.302585092994046,
            xlogy(np.ones_like(test["sample_mse"]), np.clip(test["sample_mse"], 1e-12, None)) / 2.302585092994046,
        ),
    }
    report: dict[str, object] = {}
    reduced: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for name in STAGE_ORDER:
        train_x, test_x, reduction = _reduced_train_test(validation[name], test[name])
        reduced[name] = (train_x, test_x)
        stage: dict[str, object] = {"reduction": reduction, "regression": {}}
        for target_name, (train_y, test_y) in targets.items():
            regressor = RidgeCV(alphas=np.logspace(-4, 4, 17))
            regressor.fit(train_x, train_y)
            prediction = regressor.predict(test_x)
            lower, upper = _group_bootstrap_r2(
                test_y, prediction, test["group"], repeats=1000
            )
            stage["regression"][target_name] = {
                "r2": float(r2_score(test_y, prediction)),
                "group_bootstrap_95ci": [lower, upper],
                "alpha": float(regressor.alpha_),
            }
        classifier = LogisticRegression(
            C=1.0,
            class_weight="balanced",
            max_iter=3000,
            random_state=SEED,
        )
        classifier.fit(train_x, validation["group"])
        class_prediction = classifier.predict(test_x)
        stage["range_bin"] = {
            "balanced_accuracy": float(
                balanced_accuracy_score(test["group"], class_prediction)
            ),
            "chance": float(1.0 / len(np.unique(test["group"]))),
            "cosine_silhouette": float(
                silhouette_score(test_x, test["group"], metric="cosine")
            ),
        }
        report[name] = stage
    return report, reduced


def _tsne(values: np.ndarray) -> tuple[np.ndarray, float, float]:
    scaled = StandardScaler().fit_transform(values)
    components = min(50, scaled.shape[0] - 1, scaled.shape[1])
    pca = PCA(n_components=components, svd_solver="randomized", random_state=SEED)
    reduced = pca.fit_transform(scaled)
    embedding = TSNE(
        n_components=2,
        perplexity=40.0,
        early_exaggeration=12.0,
        learning_rate="auto",
        max_iter=1500,
        init="pca",
        metric="cosine",
        random_state=SEED,
    ).fit_transform(reduced)
    trust = float(trustworthiness(reduced, embedding, n_neighbors=15, metric="cosine"))
    return embedding, trust, float(pca.explained_variance_ratio_.sum())


def _coefficient_correlations(test: dict[str, np.ndarray]) -> np.ndarray:
    result = np.zeros((6, 6), dtype=np.float64)
    for i in range(6):
        for j in range(6):
            result[i, j] = float(
                spearmanr(
                    test["forecast_coefficients"][:, i],
                    test["target_modes"][:, j],
                ).statistic
            )
    return result


def _write_matrix_csv(path: Path, matrix: np.ndarray, row_names: tuple[str, ...], col_names: tuple[str, ...]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(["row", *col_names])
        for name, row in zip(row_names, matrix):
            writer.writerow([name, *[f"{value:.10g}" for value in row]])


def _write_source_data(
    output_dir: Path,
    test: dict[str, np.ndarray],
    stage_stats: dict[str, object],
    probes: dict[str, object],
    cka: np.ndarray,
    query_cka: np.ndarray,
    query_contribution_share: np.ndarray,
    correlations: np.ndarray,
    embeddings: dict[str, np.ndarray],
) -> None:
    _write_matrix_csv(output_dir / "fig12_cka.csv", cka, STAGE_ORDER, STAGE_ORDER)
    _write_matrix_csv(
        output_dir / "fig12_query_cka.csv", query_cka, QUERY_LABELS, QUERY_LABELS
    )
    _write_matrix_csv(
        output_dir / "fig12_query_contribution_share.csv",
        query_contribution_share,
        MODE_LABELS,
        QUERY_LABELS,
    )
    _write_matrix_csv(
        output_dir / "fig12_coefficient_correlations.csv",
        correlations,
        tuple(f"learned_{name}" for name in MODE_LABELS),
        tuple(f"target_{name}" for name in MODE_LABELS),
    )
    with (output_dir / "fig12_stage_statistics.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(["stage", "effective_rank", "rank_upper_bound", "normalized_effective_rank", "mean_cosine"])
        for stage in STAGE_ORDER:
            value = stage_stats[stage]
            writer.writerow(
                [
                    stage,
                    value["effective_rank"],
                    value["rank_upper_bound"],
                    value["normalized_effective_rank"],
                    value["mean_cosine"],
                ]
            )
    with (output_dir / "fig12_probe_results.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(["stage", "target", "metric", "value", "ci_low", "ci_high"])
        for stage in STAGE_ORDER:
            for target, value in probes[stage]["regression"].items():
                low, high = value["group_bootstrap_95ci"]
                writer.writerow([stage, target, "test_r2", value["r2"], low, high])
            value = probes[stage]["range_bin"]
            writer.writerow([stage, "range_bin", "balanced_accuracy", value["balanced_accuracy"], "", ""])
            writer.writerow([stage, "range_bin", "cosine_silhouette", value["cosine_silhouette"], "", ""])
    with (output_dir / "fig12_tsne_points.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "sample_index",
                "group",
                "target_start",
                "future_mean",
                "numeric_x",
                "numeric_y",
                "layer12_x",
                "layer12_y",
            ]
        )
        for index in range(len(test["sample_index"])):
            writer.writerow(
                [
                    int(test["sample_index"][index]),
                    int(test["group"][index]),
                    int(test["target_start"][index]),
                    float(test["future_mean"][index]),
                    float(embeddings["numeric_state"][index, 0]),
                    float(embeddings["numeric_state"][index, 1]),
                    float(embeddings["gpt_layer_12"][index, 0]),
                    float(embeddings["gpt_layer_12"][index, 1]),
                ]
            )


def _plot(
    output_dir: Path,
    test: dict[str, np.ndarray],
    embeddings: dict[str, np.ndarray],
    stage_stats: dict[str, object],
    probes: dict[str, object],
    cka: np.ndarray,
    query_cka: np.ndarray,
    query_contribution_share: np.ndarray,
    correlations: np.ndarray,
    tsne_report: dict[str, object],
) -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.size": 6.6,
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )
    ink = "#202733"
    muted = "#667080"
    blue = "#2457A6"
    teal = "#168C8C"
    coral = "#C95F4A"
    gold = "#B68423"

    fig = plt.figure(figsize=(7.25, 6.55))
    grid = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.06], hspace=0.42, wspace=0.50)
    axes = [fig.add_subplot(grid[row, col]) for row in range(2) for col in range(3)]

    future_mean = test["future_mean"]
    vmin, vmax = np.quantile(future_mean, [0.02, 0.98])
    for axis, stage, title in zip(
        axes[:2],
        ("numeric_state", "gpt_layer_12"),
        ("Input numeric state", "GPT-2 layer-12 query state"),
    ):
        points = embeddings[stage]
        scatter = axis.scatter(
            points[:, 0],
            points[:, 1],
            c=future_mean,
            cmap="cividis",
            vmin=vmin,
            vmax=vmax,
            s=8,
            alpha=0.72,
            edgecolors="none",
            rasterized=True,
        )
        axis.set_title(title, fontsize=7.4, fontweight="bold", color=ink, pad=4)
        axis.set_xlabel("t-SNE 1")
        axis.set_ylabel("t-SNE 2")
        axis.set_xticks([])
        axis.set_yticks([])
        for spine in axis.spines.values():
            spine.set_visible(False)
        trust = tsne_report[stage]["trustworthiness_k15"]
        axis.text(
            0.02,
            0.02,
            f"trustworthiness = {trust:.3f}",
            transform=axis.transAxes,
            fontsize=5.6,
            color=muted,
            ha="left",
            va="bottom",
        )
    colorbar = fig.colorbar(scatter, ax=axes[:2], fraction=0.026, pad=0.018, aspect=28)
    colorbar.set_label("Future-window mean amplitude", fontsize=6.2)
    colorbar.ax.tick_params(labelsize=5.5, length=2)

    axis = axes[2]
    image = axis.imshow(cka, cmap="Blues", vmin=0.0, vmax=1.0, aspect="equal")
    axis.set_title("Layerwise linear CKA", fontsize=7.4, fontweight="bold", color=ink, pad=4)
    axis.set_xticks(range(len(STAGE_LABELS)), STAGE_LABELS, rotation=55, ha="right", fontsize=5.1)
    axis.set_yticks(range(len(STAGE_LABELS)), STAGE_LABELS, fontsize=5.1)
    axis.tick_params(length=0)
    for spine in axis.spines.values():
        spine.set_visible(False)
    cbar = fig.colorbar(image, ax=axis, fraction=0.046, pad=0.03)
    cbar.set_label("CKA", fontsize=6.2)
    cbar.ax.tick_params(labelsize=5.5, length=2)

    axis = axes[3]
    image = axis.imshow(query_cka, cmap="Blues", vmin=0.0, vmax=1.0, aspect="equal")
    axis.set_title("Projected-query complementarity", fontsize=7.4, fontweight="bold", color=ink, pad=4)
    axis.set_xticks(range(4), QUERY_LABELS, fontsize=5.6)
    axis.set_yticks(range(4), QUERY_LABELS, fontsize=5.6)
    axis.tick_params(length=0)
    for row in range(4):
        for col in range(4):
            value = query_cka[row, col]
            axis.text(
                col,
                row,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=5.2,
                color="white" if value > 0.58 else ink,
            )
    for spine in axis.spines.values():
        spine.set_visible(False)
    cbar = fig.colorbar(image, ax=axis, fraction=0.046, pad=0.03)
    cbar.set_label("Linear CKA", fontsize=6.2)
    cbar.ax.tick_params(labelsize=5.5, length=2)

    axis = axes[4]
    image = axis.imshow(
        query_contribution_share,
        cmap="YlOrRd",
        vmin=0.0,
        vmax=max(0.5, float(query_contribution_share.max())),
        aspect="auto",
    )
    axis.set_title("Query contribution to coefficients", fontsize=7.4, fontweight="bold", color=ink, pad=4)
    axis.set_xticks(range(4), QUERY_LABELS, fontsize=5.6)
    axis.set_yticks(range(6), MODE_LABELS, fontsize=5.3)
    axis.tick_params(length=0)
    for row in range(6):
        for col in range(4):
            value = query_contribution_share[row, col]
            axis.text(
                col,
                row,
                f"{100.0 * value:.0f}%",
                ha="center",
                va="center",
                fontsize=5.0,
                color="white" if value > 0.32 else ink,
            )
    for spine in axis.spines.values():
        spine.set_visible(False)
    cbar = fig.colorbar(image, ax=axis, fraction=0.046, pad=0.03)
    cbar.set_label("RMS contribution share", fontsize=6.2)
    cbar.ax.tick_params(labelsize=5.5, length=2)

    axis = axes[5]
    image = axis.imshow(correlations, cmap="RdBu_r", vmin=-1.0, vmax=1.0, aspect="equal")
    axis.set_title("Output-mode correspondence", fontsize=7.4, fontweight="bold", color=ink, pad=4)
    axis.set_xticks(range(6), MODE_LABELS, rotation=45, ha="right", fontsize=5.4)
    axis.set_yticks(range(6), MODE_LABELS, fontsize=5.4)
    axis.set_xlabel("Target log-response mode")
    axis.tick_params(length=0)
    for row in range(6):
        for col in range(6):
            value = correlations[row, col]
            axis.text(col, row, f"{value:.2f}", ha="center", va="center", fontsize=5.0, color="white" if abs(value) > 0.58 else ink)
    for spine in axis.spines.values():
        spine.set_visible(False)
    cbar = fig.colorbar(image, ax=axis, fraction=0.046, pad=0.03)
    cbar.set_label("Spearman rho", fontsize=6.2)
    cbar.ax.tick_params(labelsize=5.5, length=2)

    for label, axis in zip("abcdef", axes):
        axis.text(-0.16, 1.08, label, transform=axis.transAxes, fontsize=9, fontweight="bold", color=ink, ha="left", va="top")

    fig.subplots_adjust(left=0.075, right=0.965, bottom=0.10, top=0.965)
    stem = output_dir / "fig12_task5_representation_analysis"
    fig.savefig(stem.with_suffix(".svg"))
    fig.savefig(stem.with_suffix(".pdf"))
    fig.savefig(stem.with_suffix(".png"), dpi=450)
    fig.savefig(stem.with_suffix(".tiff"), dpi=600)
    plt.close(fig)


def main() -> None:
    analysis_parser = argparse.ArgumentParser(description="Read-only task5 representation analysis")
    analysis_parser.add_argument(
        "--run-dir",
        type=Path,
        default=Path(
            "method/V21/outputs/formal_direct_matched_t64_p64_bs62_seed2026/"
            "task5_v21_t64_p64_bs62_seed2026"
        ),
    )
    analysis_parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("paper/paper/representation_analysis"),
    )
    analysis_parser.add_argument("--validation-per-group", type=int, default=32)
    analysis_parser.add_argument("--test-per-group", type=int, default=64)
    analysis_parser.add_argument("--batch-size", type=int, default=32)
    args = analysis_parser.parse_args()

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    issues = audit_run(args.run_dir)
    if issues:
        raise RuntimeError("Task-5 representation analysis rejected the run:\n" + "\n".join(issues))
    if not torch.cuda.is_available():
        raise RuntimeError("task5 representation analysis requires the configured CUDA environment")
    device = torch.device("cuda")
    experiment_args = experiment_parser().parse_args(
        ["--task", "task5", "--device", "cuda"]
    )
    experiment_args.project_root = str(Path.cwd())
    data, _metadata = build_experiment(experiment_args)
    configuration = json.loads((args.run_dir / "configuration.json").read_text(encoding="utf-8"))
    model_values = dict(configuration["config"]["ModelConfig"])
    model_values["llm_path"] = str(Path.cwd() / "hf" / "gpt2")
    model_config = ModelConfig(**model_values)
    validation_dataset = ProviderAdapter(data.val.dataset)
    test_dataset = ProviderAdapter(data.test.dataset)
    validation_indices, validation_counts = _balanced_indices(
        validation_dataset, args.validation_per_group
    )
    test_indices, test_counts = _balanced_indices(test_dataset, args.test_per_group)

    model = SeaClutterV21(model_config).to(device).eval()
    checkpoint_path = args.run_dir / "checkpoints" / "best_mse.pt"
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model"], strict=True)

    validation = _extract(
        model, _loader(validation_dataset, validation_indices, args.batch_size), device
    )
    test = _extract(model, _loader(test_dataset, test_indices, args.batch_size), device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output_dir / "task5_representation_source_data.npz",
        **{f"validation_{name}": value for name, value in validation.items()},
        **{f"test_{name}": value for name, value in test.items()},
    )

    stage_stats: dict[str, object] = {}
    for name in STAGE_ORDER:
        rank, upper = _effective_rank(test[name])
        stage_stats[name] = {
            "effective_rank": rank,
            "rank_upper_bound": upper,
            "normalized_effective_rank": rank / max(upper, 1),
            "mean_cosine": _anisotropy(test[name]),
        }
    cka = _cka_matrix({name: test[name] for name in STAGE_ORDER})
    query_cka = _query_cka_matrix(test["query_states"])
    query_contribution_share = _query_contribution_share(model, test["query_states"])
    probes, _reduced = _probe_analysis(validation, test)
    embeddings: dict[str, np.ndarray] = {}
    tsne_report: dict[str, object] = {}
    for name in ("numeric_state", "gpt_layer_12"):
        embedding, trust, pca_explained = _tsne(test[name])
        embeddings[name] = embedding
        tsne_report[name] = {
            "method": "standardization -> PCA(<=50) -> cosine t-SNE",
            "perplexity": 40.0,
            "random_seed": SEED,
            "trustworthiness_k15": trust,
            "pca_explained_variance_ratio": pca_explained,
        }
    correlations = _coefficient_correlations(test)

    report = {
        "audit_contract": {
            "checkpoint": str(checkpoint_path.resolve()),
            "checkpoint_epoch_zero_based": int(checkpoint["epoch"]),
            "checkpoint_epoch_reported": int(checkpoint["epoch"]) + 1,
            "checkpoint_validation_mse": float(checkpoint["validation"]["normalized_mse"]),
            "read_only": True,
            "optimizer_created": False,
            "parameters_updated": False,
            "selection_role": "post-selection representation analysis only",
        },
        "sampling": {
            "validation_total": len(validation_dataset),
            "test_total": len(test_dataset),
            "validation_selected": len(validation_indices),
            "test_selected": len(test_indices),
            "rule": "within each range-bin group, choose equally spaced windows over the full split",
            "validation_per_group": validation_counts,
            "test_per_group": test_counts,
        },
        "stage_statistics": stage_stats,
        "linear_probes": probes,
        "tsne": tsne_report,
        "cka": cka.tolist(),
        "query_state_cka": query_cka.tolist(),
        "query_coefficient_rms_contribution_share": query_contribution_share.tolist(),
        "coefficient_target_mode_spearman": correlations.tolist(),
    }
    _write_json(args.output_dir / "task5_representation_analysis.json", report)
    _write_source_data(
        args.output_dir,
        test,
        stage_stats,
        probes,
        cka,
        query_cka,
        query_contribution_share,
        correlations,
        embeddings,
    )
    _plot(
        args.output_dir,
        test,
        embeddings,
        stage_stats,
        probes,
        cka,
        query_cka,
        query_contribution_share,
        correlations,
        tsne_report,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

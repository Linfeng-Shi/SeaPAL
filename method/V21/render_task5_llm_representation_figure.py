from __future__ import annotations

import csv
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np


LLM_LABELS = ("LLM input", "Layer 1", "Layer 4", "Layer 8", "Layer 12")


def _read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def _plot(output_dir: Path) -> None:
    design_rows = _read_rows(output_dir / "fig12_design_evidence.csv")
    output_rows = _read_rows(output_dir / "fig12_output_bottleneck.csv")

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
    blue = "#3568A8"
    teal = "#168C8C"
    coral = "#C95F4A"
    gold = "#B68423"
    light_teal = "#DDEEEE"

    fig = plt.figure(figsize=(7.25, 2.62))
    grid = fig.add_gridspec(1, 3, width_ratios=[1.18, 0.92, 0.90], wspace=0.52)
    axes = [fig.add_subplot(grid[0, column]) for column in range(3)]

    x = np.arange(len(design_rows))
    level_r2 = np.asarray([float(row["future_level_test_r2"]) for row in design_rows])
    variability_r2 = np.asarray(
        [float(row["future_variability_test_r2"]) for row in design_rows]
    )
    cka_to_input = np.asarray([float(row["cka_to_llm_input"]) for row in design_rows])

    axis = axes[0]
    axis.plot(
        x,
        level_r2,
        color=teal,
        marker="o",
        markersize=4.0,
        linewidth=1.45,
        label="Future level",
    )
    axis.plot(
        x,
        variability_r2,
        color=blue,
        marker="s",
        markersize=3.7,
        linewidth=1.35,
        label="Future variability",
    )
    axis.set_ylabel(r"Linear-probe test $R^2$")
    axis.set_ylim(0.58, 0.73)
    axis.set_xticks(x, LLM_LABELS, rotation=38, ha="right", fontsize=5.5)
    axis.set_title(
        "Forecast information across frozen layers",
        fontsize=7.2,
        fontweight="bold",
        color=ink,
        pad=5,
    )
    twin = axis.twinx()
    twin.plot(
        x,
        cka_to_input,
        color=muted,
        marker="D",
        markersize=3.0,
        linewidth=1.0,
        linestyle="--",
        label="CKA to LLM input",
    )
    twin.set_ylabel("CKA to input", color=muted)
    twin.tick_params(axis="y", colors=muted)
    twin.set_ylim(0.50, 1.03)
    twin.spines["top"].set_visible(False)
    lines = axis.lines + twin.lines
    axis.legend(
        lines,
        [line.get_label() for line in lines],
        loc="lower center",
        bbox_to_anchor=(0.5, 0.02),
        fontsize=5.0,
        ncol=1,
    )

    axis = axes[1]
    dimensions = np.asarray([768, 160, 640, 6], dtype=float)
    positions = np.arange(len(dimensions))
    bars = axis.bar(
        positions,
        dimensions,
        color=(blue, teal, teal, coral),
        width=0.58,
        edgecolor="white",
        linewidth=0.6,
    )
    axis.set_yscale("log")
    axis.set_xticks(
        positions,
        ("GPT-2\nquery", "Projected\nquery", "4-query\nconcatenation", "Forecast\ncoefficients"),
        fontsize=5.3,
    )
    axis.set_ylabel("Representation dimension")
    axis.set_title(
        "Direct query-to-coefficient path",
        fontsize=7.2,
        fontweight="bold",
        color=ink,
        pad=5,
    )
    for bar, value in zip(bars, dimensions):
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            value * 1.15,
            f"{int(value)}",
            ha="center",
            va="bottom",
            fontsize=5.2,
            color=ink,
        )

    axis = axes[2]
    output_ranks = np.asarray([float(row["effective_rank"]) for row in output_rows])
    cka_first = float(output_rows[0]["cka_to_next"])
    cka_second = float(output_rows[1]["cka_to_next"])
    output_labels = ("GPT-2\noutput", "Concatenated\nquery state", "Forecast\ncoefficients")
    bars = axis.bar(
        np.arange(3),
        output_ranks,
        color=(blue, teal, coral),
        width=0.58,
        edgecolor="white",
        linewidth=0.6,
    )
    axis.set_ylabel("Effective rank")
    axis.set_xticks(np.arange(3), output_labels, fontsize=5.6)
    axis.set_ylim(0, 31.5)
    axis.set_title(
        "Low-rank forecast bottleneck",
        fontsize=7.2,
        fontweight="bold",
        color=ink,
        pad=5,
    )
    for bar, value in zip(bars, output_ranks):
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.7,
            f"{value:.1f}",
            ha="center",
            va="bottom",
            fontsize=5.4,
            color=ink,
        )
    first_compression = output_ranks[0] / output_ranks[1]
    second_compression = output_ranks[1] / output_ranks[2]
    axis.annotate(
        f"{first_compression:.1f}x compression\nCKA={cka_first:.2f}",
        xy=(1, output_ranks[1] + 0.8),
        xytext=(0.52, 17.8),
        arrowprops={"arrowstyle": "->", "color": muted, "lw": 0.75},
        fontsize=5.0,
        color=muted,
        ha="center",
    )
    axis.annotate(
        f"{second_compression:.1f}x compression\nCKA={cka_second:.2f}",
        xy=(2, output_ranks[2] + 0.7),
        xytext=(1.55, 9.2),
        arrowprops={"arrowstyle": "->", "color": muted, "lw": 0.75},
        fontsize=5.0,
        color=muted,
        ha="center",
    )

    for label, axis in zip("abc", axes):
        axis.text(
            -0.17,
            1.10,
            label,
            transform=axis.transAxes,
            fontsize=9.2,
            fontweight="bold",
            color=ink,
            ha="left",
            va="top",
        )

    fig.subplots_adjust(left=0.072, right=0.970, bottom=0.235, top=0.885)
    stem = output_dir / "fig12_task5_representation_analysis"
    fig.savefig(stem.with_suffix(".svg"))
    fig.savefig(stem.with_suffix(".pdf"))
    fig.savefig(stem.with_suffix(".png"), dpi=450)
    fig.savefig(stem.with_suffix(".tiff"), dpi=600)
    plt.close(fig)


def main() -> None:
    _plot(Path("paper/paper/representation_analysis"))


if __name__ == "__main__":
    main()

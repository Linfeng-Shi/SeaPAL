from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np


LLM_STAGES = (
    "programmed_state",
    "gpt_layer_1",
    "gpt_layer_4",
    "gpt_layer_8",
    "gpt_layer_12",
)
ALL_STAGES = (
    "numeric_state",
    "programmed_state",
    "gpt_layer_1",
    "gpt_layer_4",
    "gpt_layer_8",
    "gpt_layer_12",
    "concatenated_query_state",
    "forecast_coefficients",
)

def main() -> None:
    output_dir = Path("paper/paper/representation_analysis")
    report = json.loads(
        (output_dir / "task5_representation_analysis.json").read_text(encoding="utf-8")
    )

    full_cka = np.asarray(report["cka"], dtype=float)
    indices = [ALL_STAGES.index(stage) for stage in LLM_STAGES]
    llm_cka = full_cka[np.ix_(indices, indices)]
    probes = report["linear_probes"]
    with (output_dir / "fig12_design_evidence.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "stage",
                "cka_to_llm_input",
                "future_level_test_r2",
                "future_variability_test_r2",
            ]
        )
        for index, stage in enumerate(LLM_STAGES):
            writer.writerow(
                [
                    stage,
                    llm_cka[0, index],
                    probes[stage]["regression"]["future_mean"]["r2"],
                    probes[stage]["regression"]["future_std"]["r2"],
                ]
            )

    stats = report["stage_statistics"]
    stage_index = {stage: ALL_STAGES.index(stage) for stage in ALL_STAGES}
    output_stages = ("gpt_layer_12", "concatenated_query_state", "forecast_coefficients")
    with (output_dir / "fig12_output_bottleneck.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(["stage", "effective_rank", "cka_to_next"])
        for stage, next_stage in zip(output_stages, output_stages[1:] + (None,)):
            cka = "" if next_stage is None else full_cka[stage_index[stage], stage_index[next_stage]]
            writer.writerow([stage, stats[stage]["effective_rank"], cka])

    revision = {
        "core_conclusion": (
            "SeaPAL preserves forecast information through frozen LLM layers, "
            "retains four role-specific projected query states, and concatenates "
            "them before direct linear coefficient prediction."
        ),
        "task": "task5",
        "panels": [
            "layerwise forecast information and CKA",
            "concatenated query representation and coefficient-state rank",
        ],
        "source_analysis": "task5_representation_analysis.json",
    }
    (output_dir / "fig12_design_revision.json").write_text(
        json.dumps(revision, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()

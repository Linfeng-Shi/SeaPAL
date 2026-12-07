from __future__ import annotations

import json
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Dict, Mapping

from configs._base import RADAR_JOURNAL_COMMON_RANGE_BINS

from . import trainer as trainer_module
from .ablations import (
    ABLATION_FULL_V21,
    ABLATION_NO_LLM,
    ABLATION_TIME_LLM_CONTEXT,
    ABLATION_TIME_LLM_REPROGRAMMING,
    ABLATION_VARIANTS,
    ablation_representation_snapshot,
    model_class_for_ablation,
)
from .config import DataConfig, ModelConfig, TrainConfig, project_root
from .experiments import SEA_STATES, _args, _metadata, _parse_state_list, _split
from .metrics import write_json
from .run_experiment import configs_from_args, parser as v21_parser
from .trainer import ExperimentData


TASK4_ABLATION_SPLIT = (0.4, 0.6, 0.0)

ABLATION_CONTRACTS: Dict[str, Mapping[str, str]] = {
    ABLATION_FULL_V21: {
        "label": "SeaPAL full V21 control",
        "changed_component": "none",
        "replacement": "none",
        "representation": (
            "complete V21 physical tokens, fixed prompt, two retrieved numeric examples, "
            "prototype-aligned reprogramming, frozen GPT-2, and direct four-query decoding"
        ),
    },
    ABLATION_NO_LLM: {
        "label": "SeaPAL w/o pretrained LLM",
        "changed_component": "frozen GPT-2 backbone",
        "replacement": "a randomly initialized two-layer causal Transformer at d_model=160",
        "representation": (
            "V21 numeric tokens, retrieved examples, and direct four-query decoding are retained; "
            "only pretrained GPT-2 is removed"
        ),
    },
    ABLATION_TIME_LLM_REPROGRAMMING: {
        "label": "SeaPAL w/ Time-LLM Reprogramming",
        "changed_component": "prototype-aligned full-rank orthogonal reprogramming",
        "replacement": (
            "Time-LLM vocabulary compression to 1000 learned prototypes followed by "
            "8-head query/key/value cross-attention"
        ),
        "representation": "V21 physical tokens, retrieved examples, textual context, and GPT-2 are retained",
    },
    ABLATION_TIME_LLM_CONTEXT: {
        "label": "SeaPAL w/ Time-LLM Context",
        "changed_component": "fixed physical prompt plus two retrieved numeric demonstrations",
        "replacement": (
            "Time-LLM per-window prompt containing min, max, median, trend, and top-five FFT lags"
        ),
        "representation": "V21 physical tokens, prototype-aligned reprogramming, and GPT-2 are retained",
    },
}


def parser():
    result = v21_parser()
    result.description = "V21 task4 module ablations on the fixed 0.4/0.6/0 split"
    result.set_defaults(task="task4", batch_size=32, eval_batch_size=32)
    result.add_argument("--ablation", choices=ABLATION_VARIANTS, required=True)
    return result


def build_task4_ablation_data(args) -> tuple[ExperimentData, Dict[str, object]]:
    states = sorted(set(_parse_state_list(args.sea_states)))
    if not states or any(value not in SEA_STATES for value in states):
        raise ValueError("task4 sea_states must be a comma-separated subset of 2,3,4,5")
    range_bins = str(args.radar_journal_range_bins or RADAR_JOURNAL_COMMON_RANGE_BINS)
    provider_args = _args(
        args,
        data_path=str(args.data_path or "radar_journal_all_sea_states"),
        radar_journal_sea_states=",".join(map(str, states)),
        radar_journal_recursive_data=1,
        radar_journal_range_bins=range_bins,
        radar_journal_train_ratio=TASK4_ABLATION_SPLIT[0],
        radar_journal_val_ratio=TASK4_ABLATION_SPLIT[1],
    )
    data = ExperimentData(
        train=_split(provider_args, "train"),
        val=_split(provider_args, "val"),
        test=_split(provider_args, "test"),
    )
    metadata = _metadata(
        "task4_module_ablation",
        provider_args,
        sea_states=states,
        ratios=list(TASK4_ABLATION_SPLIT),
        validation_role="ablation comparison and checkpoint selection",
        test_role="disabled by protocol because the requested test ratio is zero",
        ablation=args.ablation,
    )
    return data, metadata


def ablation_configs(args) -> tuple[DataConfig, ModelConfig, TrainConfig]:
    data_config, model_config, train_config = configs_from_args(args)
    if args.ablation == ABLATION_NO_LLM:
        model_config = replace(model_config, use_llm=False)
    elif args.ablation == ABLATION_TIME_LLM_CONTEXT:
        model_config = replace(
            model_config,
            use_llm=True,
            use_exemplar_prompt=False,
            llm_prompt_max_tokens=max(128, model_config.llm_prompt_max_tokens),
        )
    else:
        model_config = replace(model_config, use_llm=True, use_exemplar_prompt=True)
    model_config = replace(model_config, tuning_mode=True)
    train_config = replace(train_config, tuning_mode=True, skip_test=True)
    return data_config, model_config, train_config


def _validate_controlled_run(args) -> None:
    if args.task != "task4":
        raise ValueError("this entry point is intentionally restricted to task4")
    if args.radar_journal_train_ratio is not None or args.radar_journal_val_ratio is not None:
        raise ValueError("task4 ablation ratios are fixed to train/val/test=0.4/0.6/0")
    if args.disable_llm or args.disable_exemplar_prompt or args.disable_speckle:
        raise ValueError(
            "do not combine legacy disable flags with a controlled module ablation; use --ablation only"
        )


def _annotate_artifacts(
    output_dir: Path,
    variant: str,
    data: ExperimentData,
) -> None:
    contract = dict(ABLATION_CONTRACTS[variant])
    configuration_path = output_dir / "configuration.json"
    configuration = json.loads(configuration_path.read_text(encoding="utf-8"))
    configuration.update(
        {
            "method": contract["label"],
            "formal_result_eligible": False,
            "ablation_contract": {
                **contract,
                "single_component_change": variant != ABLATION_FULL_V21,
                "reference_implementation": (
                    "models/TimeLLM.py"
                    if variant in {
                        ABLATION_TIME_LLM_REPROGRAMMING,
                        ABLATION_TIME_LLM_CONTEXT,
                    }
                    else None
                ),
                "split": {"train": 0.4, "validation": 0.6, "test": 0.0},
                "test_evaluated": False,
            },
            "representation_contract": contract["representation"],
            "llm_contract": (
                "all GPT-2 parameters remain frozen; this is the matched complete-model control"
                if variant == ABLATION_FULL_V21
                else (
                    "GPT-2 is removed; the retained V21 numeric sequence is processed by a randomly "
                    "initialized two-layer causal Transformer control"
                    if variant == ABLATION_NO_LLM
                    else (
                        "all GPT-2 parameters remain frozen; Time-LLM vocabulary-prototype cross-attention "
                        "is the only replacement component"
                        if variant == ABLATION_TIME_LLM_REPROGRAMMING
                        else (
                            "all GPT-2 parameters remain frozen; the fixed prompt and retrieved demonstrations "
                            "are replaced by a Time-LLM statistical context prompt"
                        )
                    )
                )
            ),
            "query_decoding_contract": (
                "four projected 160-dimensional query states are concatenated into one 640-dimensional "
                "state and decoded by Linear(640, 6); query gating and pooling are disabled for every "
                "control and ablation"
            ),
        }
    )
    configuration["data"]["test_samples"] = len(data.test.dataset)
    write_json(configuration_path, configuration)

    result_path = output_dir / "tuning_result.json"
    result = json.loads(result_path.read_text(encoding="utf-8"))
    result.update(
        {
            "ablation": contract,
            "data_split": {"train": 0.4, "validation": 0.6, "test": 0.0},
            "test": None,
            "test_role": "disabled by the task4 ablation protocol",
        }
    )
    write_json(result_path, result)


def main() -> None:
    args = parser().parse_args()
    _validate_controlled_run(args)
    args.project_root = str(project_root())
    data_config, model_config, train_config = ablation_configs(args)
    data, metadata = build_task4_ablation_data(args)
    state_tag = "_".join(str(value) for value in sorted(_parse_state_list(args.sea_states)))
    run_name = args.run_name or (
        f"task4_v21_ablation_{args.ablation}_sea{state_tag}_split04_06_00_seed{args.seed}"
    )
    output_dir = Path(args.output_root) / run_name

    trainer_module.SeaClutterV21 = model_class_for_ablation(args.ablation)
    trainer_module.training_representation_snapshot = partial(
        ablation_representation_snapshot, args.ablation
    )
    trainer_module.train_experiment(
        run_name,
        output_dir,
        data,
        data_config,
        model_config,
        train_config,
        metadata,
    )
    _annotate_artifacts(output_dir, args.ablation, data)


if __name__ == "__main__":
    main()

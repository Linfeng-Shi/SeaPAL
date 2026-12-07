from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, Tuple

from configs._base import RADAR_JOURNAL_COMMON_RANGE_BINS
from data_provider.data_factory import data_provider
try:
    from .data import ProviderSplit
    from .trainer import ExperimentData
except ImportError:
    from data import ProviderSplit
    from trainer import ExperimentData


TASK5_DATA_PATH = (
    "radar_journal_all_sea_states/sea_state5/20221112180016_stare_HH/"
    "radar_journal_2022_20221112180016_HH_T1_seaclutter.csv"
)
TASK1_DATA_PATH = (
    "radar_journal_all_sea_states/sea_state5/20221112180016_stare_HH/"
    "radar_journal_2022_20221112180016_HH_T1_seaclutter.csv"
)
SEA_STATES = (2, 3, 4, 5)
TASK2_SEA_STATES = (4, 5)


def _parse_state_list(value: object) -> list[int]:
    result = []
    for token in str(value or "").split(","):
        token = token.strip()
        if not token:
            continue
        try:
            state = int(token)
        except ValueError as exc:
            raise ValueError(f"invalid sea-state value: {token!r}") from exc
        if state not in result:
            result.append(state)
    return result


def _split_ratios(args: SimpleNamespace) -> list[float]:
    train = float(args.radar_journal_train_ratio)
    validation = float(args.radar_journal_val_ratio)
    return [train, validation, round(1.0 - train - validation, 12)]


def _args(cli, **overrides) -> SimpleNamespace:
    # The reference task scripts use S/amplitude-only inputs. V21's audited
    # physical-input contract additionally requires historical I/Q, so only
    # this model interface uses MS while all split and target settings remain task-controlled.
    values = {
        "data": "RadarJournal",
        "root_path": str(cli.root_path),
        "data_path": str(cli.data_path or TASK5_DATA_PATH),
        "features": "MS",
        "target": "amplitude",
        "scale": 1,
        "embed": "timeF",
        "freq": "h",
        "percent": 100,
        "seasonal_patterns": "Monthly",
        "seq_len": int(cli.seq_len),
        "label_len": int(cli.label_len),
        "pred_len": int(cli.pred_len),
        "batch_size": int(cli.batch_size),
        "eval_batch_size": int(cli.eval_batch_size),
        "num_workers": int(cli.num_workers),
        "enc_in": 18,
        "dec_in": 1,
        "c_out": 1,
        "target_idx": 0,
        "train_stride": int(cli.train_stride),
        "predict_stride": int(cli.predict_stride),
        "clutter_only": 1,
        "scaler_type": "minmax",
        "shared_scaler_state": None,
        "radar_journal_feature_set": "iq_history",
        "radar_journal_train_ratio": float(
            0.7 if cli.radar_journal_train_ratio is None else cli.radar_journal_train_ratio
        ),
        "radar_journal_val_ratio": float(
            0.15 if cli.radar_journal_val_ratio is None else cli.radar_journal_val_ratio
        ),
        "radar_journal_sequence_mode": str(cli.radar_journal_sequence_mode),
        "radar_journal_split_mode": str(cli.radar_journal_split_mode),
        "radar_journal_split_seed": int(cli.radar_journal_split_seed),
        "radar_journal_split_context": str(cli.radar_journal_split_context),
        "radar_journal_roll_window": int(cli.radar_journal_roll_window),
        "radar_journal_lag_list": str(cli.radar_journal_lag_list),
        "radar_journal_range_bins": str(cli.radar_journal_range_bins),
        "radar_journal_sea_states": str(cli.sea_states if cli.task == "task4" else ""),
        "radar_journal_exclude_sea_states": "",
        "radar_journal_source_files": "",
        "radar_journal_exclude_source_files": "",
        "radar_journal_recursive_data": 0,
        "ipix_feature_set": "iq_history",
        "ipix_train_ratio": 0.7,
        "ipix_val_ratio": 0.15,
        "ipix_sequence_mode": "range_bin",
        "ipix_split_mode": "time",
        "ipix_split_seed": int(cli.seed),
        "ipix_split_context": "independent",
        "ipix_roll_window": 16,
        "ipix_lag_list": "1,2,3,5,10,20",
        "ipix_range_bins": "",
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _split(args: SimpleNamespace, flag: str) -> ProviderSplit:
    dataset, loader = data_provider(args, flag)
    return ProviderSplit(dataset, loader)


def _standard(args: SimpleNamespace) -> ExperimentData:
    return ExperimentData(_split(args, "train"), _split(args, "val"), _split(args, "test"))


def _metadata(name: str, args: SimpleNamespace, **extra) -> Dict[str, object]:
    result: Dict[str, object] = {
        "name": name,
        "provider_args": {key: value for key, value in vars(args).items() if key != "shared_scaler_state"},
        "target_domain_used_for_training": False,
    }
    result.update(extra)
    return result


def build_experiment(cli) -> Tuple[ExperimentData, Dict[str, object]]:
    task = cli.task.lower()
    if task == "task1":
        args = _args(
            cli,
            data_path=str(cli.data_path or TASK1_DATA_PATH),
            radar_journal_train_ratio=0.6,
            radar_journal_val_ratio=0.1,
            radar_journal_split_mode="range_bin",
            radar_journal_split_seed=2026,
        )
        return _standard(args), _metadata(
            "cross_range_bin",
            args,
            split_unit="complete_range_bin",
            ratios=_split_ratios(args),
        )
    if task == "task2":
        source_state = int(cli.train_sea_state)
        if source_state not in TASK2_SEA_STATES:
            raise ValueError("Task 2 train_sea_state must be one of 4,5")
        target_states = _parse_state_list(cli.test_sea_states)
        if not target_states:
            target_states = [state for state in TASK2_SEA_STATES if state != source_state]
        if any(state not in TASK2_SEA_STATES for state in target_states) or source_state in target_states:
            raise ValueError("Task 2 test_sea_states must be 4 or 5, excluding train_sea_state")
        range_bins = str(cli.radar_journal_range_bins or RADAR_JOURNAL_COMMON_RANGE_BINS)
        source = _args(
            cli,
            data_path=f"radar_journal_all_sea_states/sea_state{source_state}",
            radar_journal_sea_states=str(source_state),
            radar_journal_recursive_data=1,
            radar_journal_range_bins=range_bins,
            radar_journal_train_ratio=0.9,
            radar_journal_val_ratio=0.1,
        )
        train, validation = _split(source, "train"), _split(source, "val")
        target = deepcopy(source)
        target.data_path = "radar_journal_all_sea_states"
        target.radar_journal_sea_states = ",".join(str(state) for state in target_states)
        target.radar_journal_split_mode = "all"
        target.shared_scaler_state = train.dataset.get_scaler_state()
        target_test = _split(target, "test")
        data = ExperimentData(train, validation, target_test)
        return data, _metadata(
            "cross_sea_state",
            source,
            train_sea_state=source_state,
            test_sea_states=target.radar_journal_sea_states,
            train_val_ratios=_split_ratios(source)[:2],
            target_domain_used_for_training=False,
            test_role="external_cross_sea_state_test",
            external_test_split_mode="all",
            external_test_uses_train_scaler=True,
        )
    if task == "task3":
        source = _args(cli)
        train, validation = _split(source, "train"), _split(source, "val")
        target = _args(
            cli,
            data="IPIX",
            root_path=str(Path(cli.project_root) / "dataset" / "sea_clutter" / "IPIX_Dartmouth"),
            data_path="csv_vv_ipix_clean",
            ipix_split_mode="all",
        )
        target.shared_scaler_state = train.dataset.get_scaler_state()
        return ExperimentData(train, validation, _split(target, "test")), _metadata(
            "cross_dataset_radarjournal_to_ipix",
            source,
            target_normalization=(
                "source RadarJournal training scaler is frozen and applied to IPIX; no IPIX target-domain "
                "statistics are fitted or used"
            ),
        )
    if task == "task4":
        states = sorted(set(_parse_state_list(cli.sea_states)))
        if not states or any(value not in SEA_STATES for value in states):
            raise ValueError("task4 sea_states must be a comma-separated subset of 2,3,4,5")
        range_bins = str(cli.radar_journal_range_bins or RADAR_JOURNAL_COMMON_RANGE_BINS)
        args = _args(
            cli,
            data_path=str(cli.data_path or "radar_journal_all_sea_states"),
            radar_journal_sea_states=",".join(map(str, states)),
            radar_journal_recursive_data=1,
            radar_journal_range_bins=range_bins,
            radar_journal_train_ratio=0.2,
            radar_journal_val_ratio=0.2,
        )

        return _standard(args), _metadata("few_shot_sea_states", args, sea_states=states, ratios=_split_ratios(args))
    if task == "task5":
        args = _args(
            cli,
            radar_journal_train_ratio=0.6,
            radar_journal_val_ratio=0.1,
            radar_journal_split_seed=2026,
        )
        return _standard(args), _metadata(
            "chronological_64_step",
            args,
            ratios=_split_ratios(args),
            split_unit="time within range bin",
            registered_baseline=None,
            baseline_requirement="rerun the LSTM control with seq/label/pred = 64/64/64",
            information_protocol=(
                "historical I/Q and causal global-phase-invariant derived features; amplitude-only target/evaluation"
            ),
            matched_input_control="LSTM features=MS enc_in=18 c_out=1 must be reported separately",
        )
    raise ValueError("task must be task1, task2, task3, task4, or task5")

# SeaPAL

Code for **Sea-Clutter Amplitude Generation by Reprogramming a Frozen Language Model with Semantic Prototypes**.

SeaPAL adapts a frozen GPT-2 to sea-clutter amplitude sequences using structured I/Q features, condition-matched exemplars, semantic-prototype reprogramming, and generation queries. This repository contains the current V21 implementation and its local dependencies, baseline runners, and SDRDSP residual-detection code.

## Setup

Use Python 3.10 or 3.11 and install the dependencies:

```bash
pip install -r requirements.txt
```

Download the GPT-2 model and tokenizer into `hf/gpt2`, or supply their local directory with `--llm-path`. Obtain SDRDSP data from its provider and place the prepared sea-clutter CSV files under `dataset/sea_clutter`, or pass `--root-path`. Data, pretrained models, experiment outputs, and checkpoints are external inputs.

The source data adapter is `data_provider/dataset_radar_journal.py`. It reads I/Q and amplitude observations and the available observation metadata, constructs independent sequences for range cells, and applies the configured temporal or range-cell split.

## Training and evaluation

Run commands from the repository root. The current experiment configuration uses 64 historical samples and 64 future amplitude targets. The seven main settings are:

| Setting | Arguments |
|---|---|
| Chronological | `--task task5` |
| Cross range cell | `--task task1` |
| Sea state 4 to 5 | `--task task2 --train-sea-state 4 --test-sea-states 5` |
| Sea state 5 to 4 | `--task task2 --train-sea-state 5 --test-sea-states 4` |
| Few shot, sea state 4 | `--task task4 --sea-states 4` |
| Few shot, sea state 5 | `--task task4 --sea-states 5` |
| Few shot, sea states 4 and 5 | `--task task4 --sea-states 4,5` |

For example:

```bash
python -m method.V21.run_experiment --task task5 --batch-size 32 --eval-batch-size 32 --seed 2026 --root-path dataset/sea_clutter --llm-path hf/gpt2
```

The profiled batch size 62 requires `--batch-size 62 --eval-batch-size 62 --server-batch-override`. For seven settings on separate GPUs, configure `PROJECT_ROOT`, `PYTHON_BIN`, `GPU_LIST`, and `OUTPUT_ROOT`, then run:

```bash
bash method/V21/run_tasks_1245_seed2026_8gpu.sh
```

Use `--resume` to continue from an experiment checkpoint. Use `--evaluate-checkpoint PATH` with the same task arguments to evaluate an existing checkpoint. The complete command-line interface is available through:

```bash
python -m method.V21.run_experiment --help
```

## Components

- `method/V21/model.py`: physical features, exemplar context, numerical reprogramming, frozen LLM, query states, and amplitude output.
- `method/V21/data.py`, `experiments.py`, and `trainer.py`: data adaptation, task protocols, training, checkpointing, and evaluation.
- `method/V21/metrics.py` and `losses.py`: metric and objective implementations.
- `method/V21/ablations.py` and `run_task4_ablations.py`: controlled ablations.
- `models`, `layers`, `configs`, `utils`, and `scripts`: baseline implementations and experiment runners inherited from the research workspace.
- `detect/radar_journal_all_model_runner.py`: SDRDSP target-cell residual detection for the cross-sea-state and few-shot models.
- `detect/traditional_os_cfar.py`: order-statistic CFAR implementation.

Some retained auxiliary entry points consume existing experiment results. Their required checkpoints and outputs are generated or supplied separately. The original source files are preserved in this release; see each entry point's arguments and constants for the selected protocol.

## Checks

```bash
python -m pytest method/V21/test_v21.py method/V21/test_v21_ablations.py -q
```

These checks exercise model shapes, numerical properties, exemplar handling, and ablation interfaces without requiring the research dataset. Full experimental reproduction additionally requires the prepared SDRDSP data and pretrained GPT-2 files.

## Attribution

The experiment workspace builds on Time-LLM and the baseline implementations retained in their source files. The original Apache-2.0 license is included in `LICENSE`. Please cite the corresponding baseline papers when using their implementations.

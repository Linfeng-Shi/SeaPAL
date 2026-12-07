#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-/home/slf/Time-LLM-main}"
PYTHON_BIN="${PYTHON_BIN:-/home/slf/venvs/time_llm_v21/bin/python}"
GPU_LIST="${GPU_LIST:-0,1,2,3,4,5,6,7}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$PROJECT_ROOT/method/V21/outputs/formal_direct_matched_t64_p64_bs62_seed2026}"
LOG_ROOT="$OUTPUT_ROOT/logs"
PID_ROOT="$OUTPUT_ROOT/pids"

export PYTHONWARNINGS=ignore
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"

IFS=',' read -r -a GPUS <<< "$GPU_LIST"
if ((${#GPUS[@]} != 8)); then
    echo "Expected exactly 8 GPU ids in GPU_LIST, got: $GPU_LIST" >&2
    exit 2
fi
if [[ ! -x "$PYTHON_BIN" ]]; then
    echo "Python environment is not ready: $PYTHON_BIN" >&2
    exit 2
fi

mkdir -p "$LOG_ROOT" "$PID_ROOT"
cd "$PROJECT_ROOT"

COMMON_ARGS=(
    -u -m method.V21.run_experiment
    --seq-len 64
    --label-len 64
    --pred-len 64
    --batch-size 62
    --eval-batch-size 62
    --server-batch-override
    --seed 2026
    --radar-journal-split-seed 2026
    --device cuda
    --output-root "$OUTPUT_ROOT"
)

RUN_NAMES=(
    task1_v21_t64_p64_bs62_seed2026
    task2_v21_sea4_to_sea5_t64_p64_bs62_seed2026
    task2_v21_sea5_to_sea4_t64_p64_bs62_seed2026
    task4_v21_sea4_t64_p64_bs62_seed2026
    task4_v21_sea5_t64_p64_bs62_seed2026
    task4_v21_sea4_5_t64_p64_bs62_seed2026
    task5_v21_t64_p64_bs62_seed2026
)

RUN_ARGS=(
    "--task task1"
    "--task task2 --train-sea-state 4 --test-sea-states 5"
    "--task task2 --train-sea-state 5 --test-sea-states 4"
    "--task task4 --sea-states 4"
    "--task task4 --sea-states 5"
    "--task task4 --sea-states 4,5"
    "--task task5"
)

pids=()
names=()
for index in "${!RUN_NAMES[@]}"; do
    name="${RUN_NAMES[$index]}"
    gpu="${GPUS[$index]}"
    run_dir="$OUTPUT_ROOT/$name"
    log_path="$LOG_ROOT/$name.log"
    if [[ -f "$run_dir/final_results.json" ]]; then
        echo "[$(date '+%F %T')] skip completed $name"
        continue
    fi

    read -r -a extra_args <<< "${RUN_ARGS[$index]}"
    resume_args=()
    if [[ -f "$run_dir/checkpoints/last.pt" ]]; then
        resume_args=(--resume)
    fi
    echo "[$(date '+%F %T')] gpu=$gpu start $name resume=${#resume_args[@]}"
    CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON_BIN" "${COMMON_ARGS[@]}" \
        --run-name "$name" "${extra_args[@]}" "${resume_args[@]}" \
        >"$log_path" 2>&1 &
    pid=$!
    echo "$pid" >"$PID_ROOT/$name.pid"
    pids+=("$pid")
    names+=("$name")
done

status=0
for index in "${!pids[@]}"; do
    if wait "${pids[$index]}"; then
        echo "[$(date '+%F %T')] completed ${names[$index]}"
    else
        code=$?
        echo "[$(date '+%F %T')] failed ${names[$index]} exit=$code" >&2
        status=1
    fi
done
exit "$status"

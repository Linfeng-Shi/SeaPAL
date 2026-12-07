#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-/home/slf/Time-LLM-main}"
PYTHON_BIN="${PYTHON_BIN:-/home/slf/venvs/time_llm_v21/bin/python}"
GPU_LIST="${GPU_LIST:-0,1,2,3,4,5,6,7}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$PROJECT_ROOT/method/V21/outputs/ablations_task4_split_0p4_0p6_0_seed2026}"
LOG_ROOT="$OUTPUT_ROOT/logs"
PID_ROOT="$OUTPUT_ROOT/pids"

export PYTHONWARNINGS=ignore
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"

IFS=',' read -r -a GPUS <<< "$GPU_LIST"
if ((${#GPUS[@]} == 0)); then
    echo "GPU_LIST must contain at least one GPU id" >&2
    exit 2
fi
if [[ ! -x "$PYTHON_BIN" ]]; then
    echo "Python environment is not ready: $PYTHON_BIN" >&2
    exit 2
fi

ABLATIONS=(full_v21 no_llm time_llm_reprogramming time_llm_context)
SEA_TAGS=(sea4 sea5 sea4_5)
SEA_STATES=(4 5 4,5)
RUN_NAMES=()
RUN_ABLATIONS=()
RUN_STATES=()
for ablation in "${ABLATIONS[@]}"; do
    for index in "${!SEA_TAGS[@]}"; do
        RUN_NAMES+=("task4_v21_ablation_${ablation}_${SEA_TAGS[$index]}_split04_06_00_seed2026")
        RUN_ABLATIONS+=("$ablation")
        RUN_STATES+=("${SEA_STATES[$index]}")
    done
done

mkdir -p "$LOG_ROOT" "$PID_ROOT"
cd "$PROJECT_ROOT"

run_worker() {
    local worker_index="$1"
    local gpu="$2"
    local index name result_path log_path
    local -a resume_args
    for ((index=worker_index; index<${#RUN_NAMES[@]}; index+=${#GPUS[@]})); do
        name="${RUN_NAMES[$index]}"
        result_path="$OUTPUT_ROOT/$name/tuning_result.json"
        log_path="$LOG_ROOT/$name.log"
        if [[ -f "$result_path" ]]; then
            echo "[$(date '+%F %T')] skip completed $name"
            continue
        fi
        resume_args=()
        if [[ -f "$OUTPUT_ROOT/$name/checkpoints/last.pt" ]]; then
            resume_args=(--resume)
        fi
        echo "[$(date '+%F %T')] gpu=$gpu start $name"
        CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON_BIN" -u -m method.V21.run_task4_ablations \
            --ablation "${RUN_ABLATIONS[$index]}" \
            --sea-states "${RUN_STATES[$index]}" \
            --run-name "$name" \
            --seq-len 64 --label-len 64 --pred-len 64 \
            --batch-size 62 --eval-batch-size 62 --server-batch-override \
            --seed 2026 --radar-journal-split-seed 2026 \
            --device cuda --output-root "$OUTPUT_ROOT" \
            "${resume_args[@]}" >"$log_path" 2>&1
        echo "[$(date '+%F %T')] completed $name"
    done
}

pids=()
for worker_index in "${!GPUS[@]}"; do
    run_worker "$worker_index" "${GPUS[$worker_index]}" &
    pid=$!
    echo "$pid" >"$PID_ROOT/worker_${worker_index}.pid"
    pids+=("$pid")
done

status=0
for pid in "${pids[@]}"; do
    if ! wait "$pid"; then
        status=1
    fi
done
exit "$status"

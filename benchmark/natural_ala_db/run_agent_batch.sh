#!/usr/bin/env bash
# Batch-run structllm_v2 agent optimization for cyclic vanilla-failed cases.
#
# Cases are expected under benchmark/natural_ala_db/cases, with
# scoring.must_contact cleared and scoring.com_filter_factor set to null.
#
# Usage:
#   bash benchmark/natural_ala_db/run_agent_batch.sh --gpus 0,1
#   bash benchmark/natural_ala_db/run_agent_batch.sh --gpus 0,1 --rounds 5
#   bash benchmark/natural_ala_db/run_agent_batch.sh --cases "7yv1_I 9rxl_A" --gpus 0,1
#   bash benchmark/natural_ala_db/run_agent_batch.sh --resume
#   bash benchmark/natural_ala_db/run_agent_batch.sh --dry-run --cases "7yv1_I"

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
CASE_DIR="$SCRIPT_DIR/cases_v2"
RUNS_ROOT="$REPO_ROOT/runs/natural_ala_db_v2_260710"

# Defaults tuned for agent runs.  Baseline is skipped because vanilla was
# already evaluated when selecting this subset.
GPUS="0"
MAX_PARALLEL=""
CASES=""
ROUNDS=5
AGENT_SEEDS=2
AGENT_SAMPLES=1
VANILLA_SEEDS=1
VANILLA_SAMPLES=1
STEPS=200
SKIP_BASELINE=1
RESUME=0
DRY_RUN=0
EXTRA_ARGS=()

usage() {
    cat <<EOF
Batch-run structllm_v2 agent optimization for 14 case study.
bash benchmark/natural_ala_db/run_agent_batch.sh \
--cases "7bag_C 7tzk_C 7wmc_C 7xwo_D 7y66_E 7yuz_I 7z4s_C 8jjs_I 9dhk_C 9jwv_C 9kd4_C 9s2p_P 24hr_I" \
--gpus 1 \
--rounds 5 \
--vanilla-seeds 10 \
--vanilla-samples 5 \
--agent-seeds 2 \
--agent-samples 1 \
--no-skip-baseline \
--max-parallel 1

Usage:
  bash benchmark/natural_ala_db/run_agent_batch.sh --gpus 0
  bash benchmark/natural_ala_db/run_agent_batch.sh --gpus 0,1 --rounds 5
  bash benchmark/natural_ala_db/run_agent_batch.sh --cases "7yv1_I 9rxl_A" --gpus 0,1
  bash benchmark/natural_ala_db/run_agent_batch.sh --resume
  bash benchmark/natural_ala_db/run_agent_batch.sh --dry-run --cases "7yv1_I"

Options:
  --gpus "0,1"              Comma-separated GPU IDs. Default: $GPUS
  --max-parallel N          Concurrent case-level jobs. Default: number of GPUs
  --cases "A B C"           Space-separated case IDs. Default: all cases
  --case-dir PATH           Case directory. Default: $CASE_DIR
  --runs-root PATH          Output root. Default: $RUNS_ROOT
  --rounds N                Agent optimization rounds per case. Default: $ROUNDS
  --agent-seeds N           AF3 seeds per agent task. Default: $AGENT_SEEDS
  --agent-samples N         Diffusion samples per agent seed. Default: $AGENT_SAMPLES
  --steps N                 AF3 diffusion steps. Default: $STEPS
  --resume                  Resume existing runs/<case>/state.json
  --dry-run                 LLM planning only, no AF3 execution
  --no-skip-baseline        Run baseline anyway
  --extra "..."             Extra raw args appended to agent/orchestrator.py
  -h, --help                Show this help
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --gpus)             GPUS="$2"; shift 2 ;;
        --max-parallel)     MAX_PARALLEL="$2"; shift 2 ;;
        --cases)            CASES="$2"; shift 2 ;;
        --case-dir)         CASE_DIR="$2"; shift 2 ;;
        --runs-root)        RUNS_ROOT="$2"; shift 2 ;;
        --rounds)           ROUNDS="$2"; shift 2 ;;
        --agent-seeds)      AGENT_SEEDS="$2"; shift 2 ;;
        --agent-samples)    AGENT_SAMPLES="$2"; shift 2 ;;
        --vanilla-seeds)    VANILLA_SEEDS="$2"; shift 2 ;;
        --vanilla-samples)  VANILLA_SAMPLES="$2"; shift 2 ;;
        --steps)            STEPS="$2"; shift 2 ;;
        --resume)           RESUME=1; shift 1 ;;
        --dry-run)          DRY_RUN=1; shift 1 ;;
        --skip-baseline)    SKIP_BASELINE=1; shift 1 ;;
        --no-skip-baseline) SKIP_BASELINE=0; shift 1 ;;
        --extra)            EXTRA_ARGS+=($2); shift 2 ;;
        -h|--help)          usage; exit 0 ;;
        *) echo "Unknown option: $1"; usage; exit 1 ;;
    esac
done

IFS=',' read -ra GPU_LIST <<< "$GPUS"
N_GPUS=${#GPU_LIST[@]}
if (( N_GPUS == 0 )); then
    echo "No GPUs specified"
    exit 1
fi

if [[ -z "$MAX_PARALLEL" ]]; then
    MAX_PARALLEL="$N_GPUS"
fi

if [[ -n "$CASES" ]]; then
    read -ra CASE_LIST <<< "$CASES"
else
    mapfile -t CASE_LIST < <(find "$CASE_DIR" -mindepth 1 -maxdepth 1 -type d -printf "%f\n" | sort)
fi
N_CASES=${#CASE_LIST[@]}

if (( N_CASES == 0 )); then
    echo "No cases found in $CASE_DIR"
    exit 1
fi

mkdir -p "$RUNS_ROOT"

echo "========================================"
echo "  Agent batch: 14 case study"
echo "  Cases       : $N_CASES"
echo "  Case dir    : $CASE_DIR"
echo "  Runs root   : $RUNS_ROOT"
echo "  GPUs        : ${GPU_LIST[*]}"
echo "  Parallel    : $MAX_PARALLEL"
echo "  Rounds      : $ROUNDS"
echo "  Agent seeds : $AGENT_SEEDS"
echo "  Agent samples: $AGENT_SAMPLES"
echo "  Steps       : $STEPS"
echo "  Skip baseline: $SKIP_BASELINE"
echo "  Resume      : $RESUME"
echo "  Dry run     : $DRY_RUN"
echo "========================================"

pids=()
pid_cases=()
pid_logs=()
failed_cases=()
idx=0

wait_for_job() {
    local pid="$1"
    local case_name="$2"
    local log_file="$3"

    if wait "$pid"; then
        echo "[OK] pid=$pid case=$case_name log=$log_file"
    else
        local status=$?
        echo "[FAIL] pid=$pid case=$case_name exit=$status log=$log_file"
        failed_cases+=("$case_name")
    fi
}

launch_case() {
    local case_name="$1"
    local gpu="$2"
    local case_path="$CASE_DIR/$case_name/case.json"
    local run_dir="$RUNS_ROOT/$case_name"
    local log_dir="$run_dir/logs"
    local log_file="$log_dir/agent.log"

    mkdir -p "$log_dir"

    local cmd=(
        python "$REPO_ROOT/agent/orchestrator.py"
        --case "$case_path"
        --rounds "$ROUNDS"
        --agent-seeds "$AGENT_SEEDS"
        --agent-samples "$AGENT_SAMPLES"
        --vanilla-seeds "$VANILLA_SEEDS"
        --vanilla-samples "$VANILLA_SAMPLES"
        --steps "$STEPS"
        --gpu "$gpu"
        --runs-dir "$run_dir"
    )

    if (( SKIP_BASELINE == 1 )); then
        cmd+=(--skip-baseline)
    fi
    if (( RESUME == 1 )); then
        cmd+=(--resume)
    fi
    if (( DRY_RUN == 1 )); then
        cmd+=(--dry-run)
    fi
    if (( ${#EXTRA_ARGS[@]} > 0 )); then
        cmd+=("${EXTRA_ARGS[@]}")
    fi

    echo "[$(printf '%3d' $((idx+1)))/$N_CASES] $case_name -> GPU $gpu"
    (
        cd "$REPO_ROOT"
        PYTHONPATH="$REPO_ROOT" "${cmd[@]}"
    ) > "$log_file" 2>&1 &

    local pid=$!
    pids+=("$pid")
    pid_cases+=("$case_name")
    pid_logs+=("$log_file")
    echo "[RUN] pid=$pid case=$case_name log=$log_file"
}

for case_name in "${CASE_LIST[@]}"; do
    case_path="$CASE_DIR/$case_name/case.json"
    if [[ ! -f "$case_path" ]]; then
        echo "[SKIP] $case_name: missing $case_path"
        continue
    fi

    gpu="${GPU_LIST[$((idx % N_GPUS))]}"
    launch_case "$case_name" "$gpu"
    idx=$((idx + 1))

    while (( ${#pids[@]} >= MAX_PARALLEL )); do
        wait_for_job "${pids[0]}" "${pid_cases[0]}" "${pid_logs[0]}"
        pids=("${pids[@]:1}")
        pid_cases=("${pid_cases[@]:1}")
        pid_logs=("${pid_logs[@]:1}")
    done
done

for i in "${!pids[@]}"; do
    wait_for_job "${pids[$i]}" "${pid_cases[$i]}" "${pid_logs[$i]}"
done

echo ""
if (( ${#failed_cases[@]} > 0 )); then
    printf "%s\n" "${failed_cases[@]}" > "$RUNS_ROOT/failed_cases.txt"
    echo "Completed with ${#failed_cases[@]} failure(s). See $RUNS_ROOT/failed_cases.txt"
    exit 1
fi

echo "All $N_CASES agent jobs done."

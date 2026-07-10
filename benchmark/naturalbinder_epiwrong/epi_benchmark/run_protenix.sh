#!/bin/bash
# Run Protenix inference on all epi_benchmark inputs using directory mode.
# Seeds: 1-10, samples per seed: 5
# Usage: bash run_protenix.sh [--model MODEL] [--out DIR]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
INPUT_DIR="${SCRIPT_DIR}/input"
OUT_DIR="${SCRIPT_DIR}/output"
MODEL="protenix-v2"
SEEDS="1,2,3,4,5,6,7,8,9,10"
N_SAMPLE=5
N_STEP=200
N_CYCLE=10
PROTENIX_ROOT="${PROTENIX_ROOT:-/data/kelsey/code/Protenix}"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --model) MODEL="$2"; shift 2 ;;
        --out)   OUT_DIR="$2"; shift 2 ;;
        *) echo "Unknown arg: $1"; exit 1 ;;
    esac
done

export PYTHONPATH="${PROTENIX_ROOT}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1

echo "Input dir : ${INPUT_DIR}"
echo "Output dir: ${OUT_DIR}"
echo "Model     : ${MODEL}"
echo "Seeds     : ${SEEDS}"
echo "Samples   : ${N_SAMPLE} per seed"
echo ""

protenix pred \
    -i "${INPUT_DIR}" \
    -o "${OUT_DIR}" \
    -s "${SEEDS}" \
    -n "${MODEL}" \
    -e "${N_SAMPLE}" \
    -p "${N_STEP}" \
    -c "${N_CYCLE}" \
    --use_template false

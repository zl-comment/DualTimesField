#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 5 ]; then
  echo "Usage: $0 <REGION> <OUT_ROOT> <DEVICE> <NJOBS> <MODEL> [MODEL...]" >&2
  exit 2
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "$REPO_ROOT"

REGION="$1"
OUT_ROOT="$2"
DEVICE="$3"
NJOBS="$4"
shift 4

mkdir -p "${OUT_ROOT}/logs"
for MODEL in "$@"; do
  LOG="${OUT_ROOT}/logs/${REGION}_${MODEL}.log"
  OUT="${OUT_ROOT}/${REGION}/${MODEL}"
  if [ -f "${OUT}/frozen_best.json" ]; then
    echo "SKIP $(date -u +%Y-%m-%dT%H:%M:%SZ) region=$REGION model=$MODEL (frozen_best.json exists)" | tee -a "$LOG"
    continue
  fi
  GIT_COMMIT="$(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
  echo "START $(date -u +%Y-%m-%dT%H:%M:%SZ) region=$REGION model=$MODEL device=$DEVICE njobs=$NJOBS commit=$GIT_COMMIT" > "$LOG"
  PYTHONPATH=. PYTHONUNBUFFERED=1 .venv/bin/python -m forecasting.fair_hpo \
    --config configs/fair_sota/fair_baseline_v1.yaml \
    --region "$REGION" --model "$MODEL" --budget 12 \
    --n-jobs "$NJOBS" --device "$DEVICE" \
    --eval-2022h2-topk 3 --eval-seeds 2026 2027 2028 \
    --output "$OUT" >> "$LOG" 2>&1
  EXIT_CODE=$?
  echo "END $(date -u +%Y-%m-%dT%H:%M:%SZ) EXIT=${EXIT_CODE}" >> "$LOG"
done

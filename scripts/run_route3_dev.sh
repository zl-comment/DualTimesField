#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "$REPO_ROOT"

OUT_DIR="${OUT_DIR:-outputs/drift_adaptation/route3_dev_20261205}"
mkdir -p "$OUT_DIR"
LOG_FILE="${OUT_DIR}/run.log"
PID_FILE="${OUT_DIR}/run.pid"

BACKBONES=("$@")
if [ "${#BACKBONES[@]}" -eq 0 ]; then
  BACKBONES=(dlinear patchtst full)
fi

GPUS="${GPUS:-0 1 2 7}"
EPOCHS="${EPOCHS:-100}"
PATIENCE="${PATIENCE:-15}"
BATCH_SIZE="${BATCH_SIZE:-256}"
STAGE="${STAGE:-all}"

nohup env PYTHONPATH=. PYTHONUNBUFFERED=1 .venv/bin/python scripts/run_route3_dev_validation.py \
  --backbones "${BACKBONES[@]}" \
  --gpus $GPUS \
  --epochs "$EPOCHS" \
  --patience "$PATIENCE" \
  --batch-size "$BATCH_SIZE" \
  --stage "$STAGE" \
  --out-dir "$OUT_DIR" > "$LOG_FILE" 2>&1 < /dev/null &

PID=$!
echo "$PID" > "$PID_FILE"
echo "Launched Route 3 dev validation: PID=${PID} backbones=(${BACKBONES[*]}) gpus=(${GPUS}) stage=${STAGE}"
echo "Monitor logs: tail -f ${LOG_FILE}"

#!/usr/bin/env bash
# Overnight chain. Runs unattended: every phase is resumable (marker files) and a
# failure is recorded instead of aborting, so RESULTS.md always gets written.
set -u
BASE=/root/autodl-tmp
PY=$BASE/saga/conda/envs/saga/bin/python
REPO=$BASE/saga/workspace/saga
OUT=$BASE/outputs/nightly
LOGS=$OUT/logs
mkdir -p "$OUT" "$LOGS"
cd "$REPO" || exit 1

mark() { echo "$1 $(date +%F_%T)" >> "$OUT/progress.log"; }
mark CHAIN_START

GD="--saga-root $BASE/saga/data/scannet-saga --gt $BASE/outputs/b0-20261029/gt --sam-checkpoint $BASE/models/sam_vit_h_4b8939.pth"

# ---- phase 1: crop-scale SAM probe on all 28 low-support SAGA20 instances
if [ ! -f "$OUT/crop-probe.json" ]; then
  mark probe_start
  CUDA_VISIBLE_DEVICES=0 "$PY" tools/crop_mask_probe.py \
    --coverage "$BASE/outputs/mask-coverage.json" $GD \
    --output "$OUT/crop-probe.json" --include-covered > "$LOGS/probe.log" 2>&1
  [ -f "$OUT/crop-probe.json" ] && mark probe_done || mark probe_failed
else
  mark probe_skip
fi

# ---- phase 2: same probe with denser sampling, to check the first result holds
if [ ! -f "$OUT/crop-probe-32.json" ]; then
  mark probe32_start
  CUDA_VISIBLE_DEVICES=0 "$PY" tools/crop_mask_probe.py \
    --coverage "$BASE/outputs/mask-coverage.json" $GD --points-per-side 32 \
    --output "$OUT/crop-probe-32.json" --include-covered > "$LOGS/probe32.log" 2>&1
  [ -f "$OUT/crop-probe-32.json" ] && mark probe32_done || mark probe32_failed
else
  mark probe32_skip
fi

# ---- phase 3: report (always runs, even if earlier phases failed)
"$PY" tools/nightly_report.py > "$LOGS/report.log" 2>&1 && mark report_done || mark report_failed

mark ALLDONE

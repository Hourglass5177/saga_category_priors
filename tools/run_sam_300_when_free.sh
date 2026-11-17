#!/usr/bin/env bash
# Wait for the shared L40, then extract the remaining 300-frame SAM masks
# and measure 2D target coverage. Existing 120 masks are symlinked and skipped.
set -uo pipefail
W=/mnt/data/3dgs-research/project/work/scale
R=$W/third_party/opensplat3d
P=$W/outputs/os3d-20261118/prepared_300/scenes/8e6ff28354
LOG=$W/logs/sam300_watch.log
DONE=$W/outputs/os3d-20261118/coverage_300.done
: > "$LOG"
for i in $(seq 1 240); do
  free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')
  echo "$(date -Is) try $i free=${free}MiB" >> "$LOG"
  [ "${free:-0}" -ge 40000 ] && break
  sleep 60
done
free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')
if [ "${free:-0}" -lt 40000 ]; then
  echo "$(date -Is) ABORT free=${free}MiB" >> "$LOG"
  exit 2
fi
export PYTHONPATH="$R:$R/submodules/diff-gaussian-rasterization:$R/submodules/simple-knn"
cd "$R"
echo "$(date -Is) SAM START" >> "$LOG"
"$W/os3d-venv/bin/python" opensplat3d/masks/extract_sam_masks.py "$P" \
  --img-subdir images --output-subdir sam --sort score --compress >> "$LOG" 2>&1
rc=$?
echo "$(date -Is) SAM exit=$rc" >> "$LOG"
[ "$rc" -ne 0 ] && exit "$rc"
cd "$W/saga"
"$W/venv/bin/python" tools/measure_2d_coverage.py \
  --scene-root "$P" --gt "$W/outputs/benchmark/gt_raw/8e6ff28354.npz" \
  --output "$W/outputs/os3d-20261118/coverage_300.json" >> "$LOG" 2>&1
echo "$(date -Is) COVERAGE DONE" >> "$LOG"
touch "$DONE"

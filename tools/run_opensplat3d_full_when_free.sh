#!/usr/bin/env bash
# Wait for the shared L40 to free enough memory, then run full OpenSplat3D 8e6.
# This does not kill other users' processes and does not fake a result.
set -uo pipefail
W=/mnt/data/3dgs-research/project/work/scale
R=$W/third_party/opensplat3d
LOG=$W/logs/os3d_full_watch.log
DONE=$W/outputs/os3d-20261118/full_done
mkdir -p "$W/logs"
: > "$LOG"
for i in $(seq 1 360); do
  free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')
  echo "$(date -Is) try $i free=${free}MiB" >> "$LOG"
  if [ "${free:-0}" -ge 40000 ]; then
    break
  fi
  sleep 60
done
free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')
if [ "${free:-0}" -lt 40000 ]; then
  echo "$(date -Is) ABORT: GPU did not free enough (free=${free}MiB)" >> "$LOG"
  exit 2
fi
export PYTHONPATH="$R:$R/submodules/diff-gaussian-rasterization:$R/submodules/simple-knn"
export CUDA_HOME=/usr TORCH_CUDA_ARCH_LIST=8.9
cd "$R"
echo "$(date -Is) START full training" >> "$LOG"
"$W/os3d-venv/bin/python" opensplat3d/train.py \
  --config "$W/saga/configs/opensplat3d/8e6_full.yaml" --seed 0 >> "$LOG" 2>&1
rc=$?
echo "$(date -Is) train exit=$rc" >> "$LOG"
if [ "$rc" -ne 0 ]; then exit "$rc"; fi
model=$(find "$W/outputs/os3d-20261118/runs/8e6_full" -name config.yaml -printf '%h\n' | sort | tail -1)
if [ -z "$model" ]; then echo "$(date -Is) NO_MODEL" >> "$LOG"; exit 3; fi
if [ ! -f "$model/clustering/labels.npy" ]; then
  echo "$(date -Is) CLUSTER $model" >> "$LOG"
  "$W/os3d-venv/bin/python" -m opensplat3d.cluster.hdbscan "$model" --min-size 32 --min-samples 16 >> "$LOG" 2>&1
fi
if [ -f "$model/clustering/labels.npy" ]; then
  echo "$model" > "$DONE"
  echo "$(date -Is) DONE $model" >> "$LOG"
else
  echo "$(date -Is) NO_LABELS" >> "$LOG"
  exit 4
fi

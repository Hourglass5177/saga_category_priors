#!/usr/bin/env bash
# A then B: (A) 120-frame SAGA geometry + 24D/30k frozen features;
# (B) 300-frame 3DGS with densification capped at 5k to reduce floaters.
set -uo pipefail
W=/mnt/data/3dgs-research/project/work/scale
R=$W/third_party/opensplat3d
LOG=$W/logs/AB_watch.log
: > "$LOG"
for i in $(seq 1 360); do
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
export CUDA_HOME=/usr TORCH_CUDA_ARCH_LIST=8.9
cd "$R"

# ---------- A: feature capacity on fixed SAGA geometry ----------
echo "$(date -Is) A START" >> "$LOG"
"$W/os3d-venv/bin/python" opensplat3d/train.py \
  --config "$W/saga/configs/opensplat3d/8e6_feature24.yaml" --seed 0 >> "$LOG" 2>&1
a_rc=$?
echo "$(date -Is) A train exit=$a_rc" >> "$LOG"
if [ "$a_rc" -eq 0 ]; then
  model=$(find "$W/outputs/os3d-20261118/runs/8e6_feature24" -name labels.npy -printf '%h\n' 2>/dev/null | head -1)
  if [ -n "$model" ]; then
    model=${model%/clustering}
    "$W/venv/bin/python" "$W/saga/tools/labels_to_pred.py" \
      --labels "$model/clustering/labels.npy" \
      --ply "$W/outputs/scannetpp/prepared_small/scenes/8e6ff28354/output_models/point_cloud/iteration_30000/scene_point_cloud.ply" \
      --pred "$W/outputs/benchmark/preds/os3d_feature24" >> "$LOG" 2>&1
    "$W/venv/bin/python" "$W/saga/tools/scannetpp_eval.py" \
      --gt "$W/outputs/benchmark/gt_raw" \
      --predictions "$W/outputs/benchmark/preds/os3d_feature24" \
      --scene 8e6ff28354 \
      --saga-root "$W/outputs/scannetpp/prepared_small/scenes" \
      --output "$W/outputs/os3d-20261118/eval_feature24.json" >> "$LOG" 2>&1
    echo "$(date -Is) A eval done" >> "$LOG"
  else
    echo "$(date -Is) A NO_LABELS" >> "$LOG"
  fi
fi

# ---------- B: 300-frame reconstruction with capped densification ----------
echo "$(date -Is) B START" >> "$LOG"
P=$W/outputs/os3d-20261118/prepared_300/scenes/8e6ff28354
M=$W/outputs/os3d-20261118/models_300_cap/8e6
mkdir -p "$M"
cd "$W/saga"
"$W/env-saga/bin/python" train_scene.py -s "$P" -m "$M" -r 2 --iterations 30000 \
  --data_device cuda --sparse_path "$P/sparse/0" --images_path "$P/images" \
  --densify_until_iter 5000 >> "$LOG" 2>&1
b_rc=$?
echo "$(date -Is) B train exit=$b_rc" >> "$LOG"
if [ "$b_rc" -eq 0 ]; then
  "$W/venv/bin/python" tools/measure_8e6_reconstruction.py \
    --ply "$W/outputs/scannetpp/prepared_small/scenes/8e6ff28354/output_models/point_cloud/iteration_30000/scene_point_cloud.ply" \
    --ply "$M/point_cloud/iteration_30000/scene_point_cloud.ply" \
    --gt "$W/outputs/benchmark/gt_raw/8e6ff28354.npz" \
    --output "$W/outputs/os3d-20261118/support_120_vs_300cap.json" >> "$LOG" 2>&1
  echo "$(date -Is) B support done" >> "$LOG"
fi
echo "$(date -Is) AB DONE" >> "$LOG"

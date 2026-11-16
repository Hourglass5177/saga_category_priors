#!/usr/bin/env bash
# Build one ScanNet++ benchmark scene end to end, then free its large masks.
set -euo pipefail
sid="${1:?usage: run_benchmark_scene.sh <sid>}"
W=/mnt/data/3dgs-research/project/work/scale
E="$W/env-saga/bin/python"
V="$W/venv/bin/python"
ROOT="$W/outputs/benchmark"
S="$ROOT/prepared/scenes/scenes/$sid"
M="$ROOT/models/$sid"
P="$ROOT/preds/a0"
GT="$ROOT/gt_raw"
mkdir -p "$S/saga/masks" "$S/saga/mask_scales" "$P/$sid" "$GT"
mkdir -p "$S/output_models/point_cloud/iteration_30000"
ln -sf "$M/point_cloud/iteration_15000/scene_point_cloud.ply" "$S/output_models/point_cloud/iteration_30000/scene_point_cloud.ply"
ln -sf "$M/cfg_args" "$S/output_models/cfg_args"
mask_count=$(find "$S/saga/masks" -maxdepth 1 -name 'frame_*.pt' 2>/dev/null | wc -l)
if [ "$mask_count" -lt 100 ]; then
  "$E" "$W/saga/tools/run_amg.py" --scene-root "$S" --output-dir "$S/saga/masks" --frames 120 --points-per-side 32
fi
if ! ls "$S/saga/mask_scales"/*.pt >/dev/null 2>&1; then
  "$E" "$W/saga/get_scale.py" --sh_degree 0 --masks_path "$S/saga/masks" --point_cloud_path "$M/point_cloud/iteration_15000/scene_point_cloud.ply" --sparse_path "$S/fastRecon/dense/sparse/0" --images_path "$S/fastRecon/dense/sparse/0/images" --mask_scales_path "$S/saga/mask_scales" --progress_path "$S/saga/scale_progress.jsonl"
fi
if [ ! -f "$S/saga/contrastive_feature_point_cloud.ply" ]; then
  "$E" "$W/saga/train_contrastive_feature.py" --sh_degree 0 --feature_dim 32 --resolution 2 --images_path "$S/fastRecon/dense/sparse/0/images" --sparse_path "$S/fastRecon/dense/sparse/0" --masks_path "$S/saga/masks" --mask_scales_path "$S/saga/mask_scales" --point_cloud_path "$M/point_cloud/iteration_15000/scene_point_cloud.ply" --contrastive_feature_point_cloud_path "$S/saga/contrastive_feature_point_cloud.ply" --scale_gate_path "$S/saga/scale_gate.pt" --iterations 5000 --num_sampled_rays 200 --progress_path "$S/saga/feature_progress.jsonl"
fi
"$V" "$W/saga/tools/scale_adaptive_cluster.py" --saga-root "$ROOT/prepared/scenes/scenes" --scene "$sid" --mode a0 --out "$P/$sid"
"$V" "$W/saga/tools/scannetpp_gt.py" --sid "$sid" --raw-root /mnt/3dgs-archive/scannetpp_raw --vocab raw --output "$GT"
"$V" "$W/saga/tools/scannetpp_eval.py" --gt "$GT" --predictions "$P" --scene "$sid" --saga-root "$ROOT/prepared/scenes/scenes" --output "$ROOT/eval_${sid}_a0.json"
rm -rf "$S/saga/masks"
echo "done $sid"

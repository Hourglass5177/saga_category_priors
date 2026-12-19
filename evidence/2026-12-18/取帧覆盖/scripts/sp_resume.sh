#!/bin/bash
# 12-19 l40 意外关机后续跑：SAM 3 同样的提速设置续跑（已有帧跳过）；补训没训完的场景；
# 之后同 sp_finish.sh：半分辨率 -> 老师管线 -> 等 SAM 3 -> 合并新基线 B -> 先验实验
set -u
W=/mnt/data/3dgs-research/project/work/scale; O=$W/outputs; T=$O/teacher
L=$O/benchmark/logs_val50sp; S=/home/hust/3dgs-research/runtime/s11spread; TQ=$T/spp-v50sp
PY=$W/env-saga/bin/python; VLM=/home/hust/3dgs-research/envs/vlm/bin/python
WT=/home/hust/3dgs-research/cloud-root/autodl-tmp/saga/workspace/saga/weights
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
cd $W/saga-restart
echo "$(date +%m-%d_%H:%M) 关机后续跑"
(
  export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  for try in 1 2 3 4 5 6; do
    $VLM tools/open_vocab_2d.py --method sam3 --need-mib 4300 --config $S/scannetpp_val50sp.json --out $S/S \
      --scenes $S/val50sp.json --prompt-batch 43 --fast --compile >> $L/sam3-fast.log 2>&1
    rc=$?; echo "sam3 try $try rc $rc"; [ $rc -eq 0 ] && break; sleep 60
  done
  echo "$(date +%H:%M) SAM3DONE 帧 $(find $S/S -name 'frame_*.json' | wc -l)"
) &
SAMPID=$!
PREP=$O/benchmark/prepared_val50sp; MOD=$O/benchmark/models_val50sp
for sid in $(python3 -c "import json;print(' '.join(json.load(open('$S/val50sp.json'))['scenes']))"); do
  SRC=$PREP/scenes/$sid; SP=$SRC/fastRecon/dense/sparse/0; OUT=$MOD/$sid
  [ -f $SRC/output_models/point_cloud/iteration_30000/scene_point_cloud.ply ] && continue
  mkdir -p $OUT
  $PY train_scene.py -s $SRC -m $OUT --sparse_path $SP --images_path $SP/images -r 2 --sh_degree 3 \
    --iterations 15000 --densify_until_iter 3000 --save_iterations 15000 --test_iterations 99999 --quiet > $L/train-$sid.log 2>&1
  rc=$?
  if [ $rc = 0 ] && [ -f $OUT/point_cloud/iteration_15000/scene_point_cloud.ply ]; then
    mkdir -p $SRC/output_models/point_cloud/iteration_30000
    ln -sfn $OUT/point_cloud/iteration_15000/scene_point_cloud.ply $SRC/output_models/point_cloud/iteration_30000/scene_point_cloud.ply
    cp $OUT/cfg_args $SRC/output_models/cfg_args 2>/dev/null
  fi
  echo "train $sid $rc"
done
echo "$(date +%H:%M) TRAINDONE 训好 $(ls $O/benchmark/prepared_val50sp/scenes/*/output_models/point_cloud/iteration_30000/scene_point_cloud.ply 2>/dev/null | wc -l)"
$PY tools/scannetpp_downscale_scenes.py --config $S/scannetpp_val50sp.json --scale 0.5 --out $O/benchmark/scenes_half_val50sp \
  --config-out $S/scannetpp_val50sp_half.json > $L/downscale.log 2>&1; echo "downscale $?"
mkdir -p $TQ
$PY tools/make_teacher_jobs.py --scenes $S/scannetpp_val50sp_half.json --run spp-v50sp --out-root $TQ \
  --jobs $TQ/jobs.jsonl --python $PY --weights $WT --pythonpath $W/saga/third_party/GroundingDINO \
  --sh-degree 3 --rotate none --label-mode span --feature-iterations 0 --seed 42 --need-mib 10000 --postprocess-need-mib 3500 \
  > $L/make_jobs.log 2>&1; echo "jobs $?"
$PY tools/gpu_queue.py --jobs $TQ/jobs.jsonl --status $TQ/queue-status.json \
  --need 10000 --workers 2 --settle 60 --retries 1 --log-dir $TQ/logs > $TQ/queue.log 2>&1 < /dev/null
echo "$(date +%H:%M) queue done rc $? b0 $(ls $TQ/b0/*/output.json 2>/dev/null | wc -l)"
wait $SAMPID
$PY tools/detect_first_3d.py --pred $S/S --saga-root $TQ/saga_root --lift project --overlap 0.3 --route size \
  --base $TQ/b0 --cache $S/cache-S --scenes $S/val50sp.json --df-score-scale 0.3 --protect-large --df-max-diag 100 \
  --out $S/B > $L/merge.log 2>&1; echo "merge $?"
echo "$(date +%H:%M) BUILDDONE"
bash $S/scripts/sp_prior.sh >> $S/prior.out 2>&1

#!/bin/bash
# 方案 2：val50 42 场景用"整段视频均匀取 120 帧"重建，其余流程和参数与当时的 val50 相同
# 准备 -> 3DGS（两路）+ SAM 3（并行）-> 半分辨率 -> 老师管线 b1/b0 -> 合并得到新基线 B
set -u
W=/mnt/data/3dgs-research/project/work/scale; O=$W/outputs; T=$O/teacher; M=$O/scannetpp/mirror
RAW=$O/scannetpp/raw_val50; PREP=$O/benchmark/prepared_val50sp; MOD=$O/benchmark/models_val50sp
L=$O/benchmark/logs_val50sp; S=/home/hust/3dgs-research/runtime/s11spread; TQ=$T/spp-v50sp
PY=$W/env-saga/bin/python; VLM=/home/hust/3dgs-research/envs/vlm/bin/python
WT=/home/hust/3dgs-research/cloud-root/autodl-tmp/saga/workspace/saga/weights
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
mkdir -p $L $S $MOD; cd $W/saga-restart
SCENES=$(python3 -c "import json;print(' '.join(json.load(open('$O/v50xfer/val50.json'))['scenes']))")
echo "$(date +%m-%d_%H:%M) 开始，场景 $(echo $SCENES | wc -w) 个"

# 0. 等下载完
while pgrep -f "rfetch.py.*scannetpp_eval" > /dev/null; do sleep 30; done
n=0; for sid in $SCENES; do [ -s $RAW/data/$sid/iphone/rgb.mkv ] && [ -s $RAW/data/$sid/iphone/pose_intrinsic_imu.json ] && n=$((n+1)); done
echo "$(date +%H:%M) 视频齐 $n 个"

# 1. 场景准备（6 路）
for sid in $SCENES; do
  while [ $(jobs -r | wc -l) -ge 6 ]; do sleep 5; done
  ( [ -f $PREP/scenes/$sid/scannetpp_prep_report.json ] || $PY tools/scannetpp_scene_prep.py --sid $sid --raw-root $RAW --output $PREP \
      --max-frames 120 --frame-stride 10 --points 200000 --image-source mkv --spread-frames > $L/prep-$sid.log 2>&1
    echo "prep $sid $?" ) &
done
wait; echo "$(date +%H:%M) PREPDONE"

# 2. 配置（准备自检通过的场景）
$PY - << PYEOF
import json, pathlib
prep = pathlib.Path("$PREP/scenes"); scenes = {}
for sid in "$SCENES".split():
    rep = prep / sid / "scannetpp_prep_report.json"
    if rep.is_file() and json.load(open(rep))["checks"]["passed"]:
        scenes[sid] = str(prep / sid)
cfg = {"description": "val50 42 场景，整段视频均匀取 120 帧（--spread-frames），其余同 val50",
       "sh_degree": 3, "gt_raw": "$O/benchmark/gt_raw_val50", "gt_saga20": "$O/v50xfer/gt_saga20_val50", "scenes": scenes}
pathlib.Path("$S/scannetpp_val50sp.json").write_text(json.dumps(cfg, indent=1))
pathlib.Path("$S/val50sp.json").write_text(json.dumps({"scenes": sorted(scenes)}))
print("scenes kept", len(scenes))
PYEOF
KEEP=$(python3 -c "import json;print(' '.join(json.load(open('$S/val50sp.json'))['scenes']))")

# 3. SAM 3（后台，与训练并行；与当时同参：--prompt-batch 8）
(
  export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  for try in 1 2 3 4 5 6; do
    $VLM tools/open_vocab_2d.py --method sam3 --need-mib 4300 --config $S/scannetpp_val50sp.json --out $S/S \
      --scenes $S/val50sp.json --prompt-batch 8 >> $L/sam3.log 2>&1
    rc=$?; echo "sam3 try $try rc $rc"; [ $rc -eq 0 ] && break; sleep 60
  done
  echo "$(date +%H:%M) SAM3DONE 帧 $(find $S/S -name 'frame_*.json' | wc -l)"
) &
SAMPID=$!

# 4. 3DGS 两路（与当时同参）
train_one() {
  sid=$1; SRC=$PREP/scenes/$sid; SP=$SRC/fastRecon/dense/sparse/0; OUT=$MOD/$sid
  [ -f $SRC/output_models/point_cloud/iteration_30000/scene_point_cloud.ply ] && return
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
}
lane() { i=0; for sid in $KEEP; do [ $((i % 2)) = $1 ] && train_one $sid; i=$((i+1)); done; }
lane 0 & P0=$!; lane 1 & P1=$!; wait $P0 $P1
echo "$(date +%H:%M) TRAINDONE"

# 5. 半分辨率 + 老师管线（与当时同参；队列 settle 60）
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

# 6. 等 SAM 3，合并得到新基线 B（与当时同参）
wait $SAMPID
$PY tools/detect_first_3d.py --pred $S/S --saga-root $TQ/saga_root --lift project --overlap 0.3 --route size \
  --base $TQ/b0 --cache $S/cache-S --scenes $S/val50sp.json --df-score-scale 0.3 --protect-large --df-max-diag 100 \
  --out $S/B > $L/merge.log 2>&1; echo "merge $?"
echo "$(date +%H:%M) BUILDDONE"

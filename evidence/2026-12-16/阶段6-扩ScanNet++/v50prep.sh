#!/bin/bash
# 新 50 场景（官方 nvs_sem_val）：等下载齐 -> 拼官方目录 -> 原始词表真值 -> 场景准备（与旧 10 场景同参）
set -u
W=/mnt/data/3dgs-research/project/work/scale; O=$W/outputs; M=$O/scannetpp/mirror
RAW=$O/scannetpp/raw_val50; PREP=$O/benchmark/prepared_val50; GR=$O/benchmark/gt_raw_val50
PY=$W/env-saga/bin/python; L=$O/benchmark/logs_val50
mkdir -p $L $GR; cd $W/saga-restart
ready() { [ -f $M/anno/scannet++/data/$1/scans/segments_anno.json ] && [ -f $M/anno/scannet++/data/$1/scans/mesh_aligned_0.05_semantic.ply ] \
  && [ -f $M/eval/scannetpp_eval/data/$1/iphone/rgb.mkv ] && [ -f $M/eval/scannetpp_eval/data/$1/iphone/pose_intrinsic_imu.json ]; }
left=$(cat $M/nvs_sem_val.txt)
while [ -n "$left" ]; do
  next=""
  for sid in $left; do
    if ! ready $sid; then next="$next $sid"; continue; fi
    $PY tools/scannetpp_mirror_root.py --anno $M/anno/scannet++ --iphone $M/eval/scannetpp_eval --out $RAW --sid $sid > /dev/null
    [ -f $GR/$sid.npz ] || $PY tools/scannetpp_gt.py --sid $sid --raw-root $RAW --vocab raw --output $GR > $L/gt-$sid.log 2>&1
    echo "gt $sid $?"
    [ -f $PREP/scenes/$sid/scannetpp_prep_report.json ] || $PY tools/scannetpp_scene_prep.py --sid $sid --raw-root $RAW --output $PREP \
      --max-frames 120 --frame-stride 10 --points 200000 --image-source mkv > $L/prep-$sid.log 2>&1
    echo "prep $sid $?"
  done
  left=$next
  [ -n "$left" ] && sleep 60
done
echo PREPDONE

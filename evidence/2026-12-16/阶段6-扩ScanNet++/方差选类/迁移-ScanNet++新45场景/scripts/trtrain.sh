#!/bin/bash
# 新 ScanNet++ 场景（tr45）3DGS 训练（与旧场景同参：-r 2、15000 步、加密到 3000 步、sh 3），等 GPU 空出再跑；用法：bash trtrain.sh <场景清单>（两份清单并行跑两路）；训练完把 15000 步链成 iteration_30000
set -u
W=/mnt/data/3dgs-research/project/work/scale; O=$W/outputs; M=$O/scannetpp/mirror
PREP=$O/benchmark/prepared_tr; MOD=$O/benchmark/models_tr; L=$O/benchmark/logs_tr
PY=$W/env-saga/bin/python
LIST=$(readlink -f $1); [ -s "$LIST" ] || { echo "清单 $1 不存在"; exit 1; }
cd $W/saga-restart
free_mib() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -n 1; }
left=$(cat $LIST)
while [ -n "$left" ]; do
  next=""
  for sid in $left; do
    SRC=$PREP/scenes/$sid; SP=$SRC/fastRecon/dense/sparse/0; OUT=$MOD/$sid
    if [ -f $SRC/output_models/point_cloud/iteration_30000/scene_point_cloud.ply ]; then continue; fi
    if [ ! -f $SRC/scannetpp_prep_report.json ]; then
      grep -q "prep $sid" $O/benchmark/logs_tr/prep.out 2>/dev/null && { echo "train $sid no-prep"; continue; }
      next="$next $sid"; continue; fi
    if ! python3 -c "import json,sys; sys.exit(0 if json.load(open('$SRC/scannetpp_prep_report.json'))['checks']['passed'] else 1)"; then
      echo "train $sid check-failed"; continue; fi
    while [ $(free_mib) -lt 12000 ]; do sleep 60; done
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
  left=$next
  [ -n "$left" ] && sleep 60
done
echo TRAINDONE

#!/bin/bash
set -u
W=/mnt/data/3dgs-research/project/work/scale; R=/home/hust/3dgs-research/runtime/teacher; T=$W/outputs/teacher; V=$T/v5
SC=$R/refin/spp-dev.json; cd $W/saga-restart; PY=../env-saga/bin/python
for arm in r0 r1a r1b; do
  M=""; [ $arm != r0 ] && M="--models $V/recon/$arm"
  $PY tools/recon_small_probe.py --gt $W/outputs/benchmark/gt_saga20 --saga-root $T/spp-t1h/saga_root --scenes $SC --sh-degree 3 $M --label $arm --output $V/probe/$arm-dev.json > $V/probe/$arm-dev.log 2>&1; echo "probe $arm $?"
done
# memory test of the downstream pipeline on the largest standard-densified scene
echo "{\"scenes\": [\"8e6ff28354\"]}" > $V/one-8e6.json
( while true; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits; sleep 10; done ) > $V/gpu-r1a-8e6.txt &
mon=$!
bash $V/v5down.sh r1a $V/one-8e6.json "$V/recon/r1a/SID/point_cloud/iteration_30000/scene_point_cloud.ply"
kill $mon
echo S1FIXDONE

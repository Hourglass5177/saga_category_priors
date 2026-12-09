#!/bin/bash
set -u
W=/mnt/data/3dgs-research/project/work/scale; R=/home/hust/3dgs-research/runtime/teacher; T=$W/outputs/teacher; V=$T/v5
SC=$R/refin/spp-dev.json; SCENES=$(python3 -c "import json;print(\" \".join(json.load(open(\"$SC\"))[\"scenes\"]))")
for arm in r2 r2np r2rand; do
  case $arm in r2) F="--focus-mode mask"; M=prior;; r2np) F="--focus-mode mask"; M=off;; r2rand) F="--focus-mode random --focus-seed 0"; M=prior;; esac
  for s in $SCENES; do bash $V/v5train.sh $arm $s -r 2 $F --focus-masks $V/focus/$M/$s.npz; done
  cd $W/saga-restart; ../env-saga/bin/python tools/recon_small_probe.py --gt $W/outputs/benchmark/gt_saga20 --saga-root $T/spp-t1h/saga_root --scenes $SC --sh-degree 3 --models $V/recon/$arm --label $arm --output $V/probe/$arm-dev.json > $V/probe/$arm-dev.log 2>&1; echo "probe $arm $?"
done
echo S2TRAINDONE
for arm in r1a r2 r2np r2rand; do
  bash $V/v5down.sh $arm $SC "$V/recon/$arm/SID/point_cloud/iteration_30000/scene_point_cloud.ply"
done
echo S2DONE

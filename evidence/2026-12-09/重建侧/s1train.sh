#!/bin/bash
set -u
W=/mnt/data/3dgs-research/project/work/scale; R=/home/hust/3dgs-research/runtime/teacher; T=$W/outputs/teacher; V=$T/v5
SC=$R/refin/spp-dev.json; SCENES=$(python3 -c "import json;print(\" \".join(json.load(open(\"$SC\"))[\"scenes\"]))")
for arm in r1a r1b; do
  if [ $arm = r1a ]; then RES=2; else RES=1; fi
  for s in $SCENES; do bash $V/v5train.sh $arm $s -r $RES; done
  cd $W/saga-restart; ../env-saga/bin/python tools/recon_small_probe.py --gt $W/outputs/benchmark/gt_saga20 --saga-root $T/spp-t1h/saga_root --scenes $SC --sh-degree 3 --models $V/recon/$arm --label $arm --output $V/probe/$arm-dev.json > $V/probe/$arm-dev.log 2>&1; echo "probe $arm $?"
done
echo S1TRAINDONE

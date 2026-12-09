#!/bin/bash
# usage: v5down.sh <arm> <scenes.json> <ply-template with SID>  ; then eval fix/cstar
set -u
W=/mnt/data/3dgs-research/project/work/scale; T=$W/outputs/teacher; V=$T/v5; arm=$1; SC=$2; TPL=$3
cd $W/saga-restart; PY=../env-saga/bin/python
for s in $(python3 -c "import json;print(\" \".join(json.load(open(\"$SC\"))[\"scenes\"]))"); do
  if [ -f $V/down/$arm/cstar/$s/output.json ]; then echo "$arm $s exists"; continue; fi
  ply=$(readlink -f ${TPL//SID/$s})
  $PY tools/with_masks.py --scratch /tmp/v5scratch -- bash $V/v5stages.sh --masks-path $T/spp-t1h/work/$s/masks $arm $s $ply
done
for a in fix cstar; do
  $PY tools/eval_protocol.py --predictions $V/down/$arm/$a --gt $W/outputs/benchmark/gt_saga20 --saga-root $V/root/$arm --scenes $SC --min-mapped 0.85 --bootstrap 200 --skip-strata --output $V/down/$arm/eval_$a.json > $V/down/$arm/eval_$a.log 2>&1; echo "eval $arm $a $?"
done

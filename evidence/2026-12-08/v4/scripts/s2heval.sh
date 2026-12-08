#!/bin/bash
set -u
W=/mnt/data/3dgs-research/project/work/scale; R=/home/hust/3dgs-research/runtime/teacher; T=$W/outputs/teacher
cd $W/saga-restart; PY=../env-saga/bin/python; H=$W/outputs/teacher/v4/holdout
declare -A GT=([sn]=$W/outputs/gt [spp]=$W/outputs/benchmark/gt_saga20)
declare -A ROOT=([sn]=$R/sn-t1/saga_root [spp]=$T/spp-t1h/saga_root)
declare -A MM=([sn]=0.9 [spp]=0.85)
until grep -q HOLDQDONE $W/outputs/teacher/v4/s2hold.log; do sleep 60; done
for ds in sn spp; do for a in cstar-prior cstar-agnostic cstar-shuffle0 cstar-ungated; do
  $PY tools/eval_protocol.py --predictions $H/$ds/$a --gt ${GT[$ds]} --saga-root ${ROOT[$ds]} --scenes $H/$ds-holdout.json --min-mapped ${MM[$ds]} --bootstrap 200 --output $H/$ds/eval_$a.json > $H/$ds/eval_$a.log 2>&1 &
done; done; wait
echo HEVALDONE

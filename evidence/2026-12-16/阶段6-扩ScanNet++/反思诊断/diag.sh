#!/bin/bash
# 诊断：val50 42 场景 vs 新 45 场景，基线 B 的边界上限（含先验盒拆解）和归因
set -u
W=/mnt/data/3dgs-research/project/work/scale; O=$W/outputs; X=$O/v50xfer; T=$O/teacher
S9=/home/hust/3dgs-research/runtime/s9tr; D=$S9/diag; PY=$W/env-saga/bin/python
mkdir -p $D; cd $W/saga-restart
A="--prior configs/priors/scannetpp-train.json --min-mapped 0.80"
$PY tools/boundary_headroom.py --predictions $X/B --gt $X/gt_saga20_val50 --saga-root $X/xyzroot --scenes $X/val50.json $A --output $D/bh-val50.json > $D/bh-val50.log 2>&1 &
$PY tools/boundary_headroom.py --predictions $S9/B --gt $O/benchmark/gt_saga20_tr --saga-root $T/spp-tr/saga_root --scenes $S9/tr.json --prior configs/priors/scannetpp-train-ex45.json --min-mapped 0.80 --output $D/bh-tr45.json > $D/bh-tr45.log 2>&1 &
$PY $S9/scripts/attribution.py $X/B $X/gt_saga20_val50 $X/xyzroot $X/val50.json configs/priors/scannetpp-train.json 0.80 > $D/at-val50.log 2>&1 &
$PY $S9/scripts/attribution.py $S9/B $O/benchmark/gt_saga20_tr $T/spp-tr/saga_root $S9/tr.json configs/priors/scannetpp-train-ex45.json 0.80 > $D/at-tr45.log 2>&1 &
$PY $S9/scripts/attribution.py $X/R2/s55 $X/gt_saga20_val50 $X/xyzroot $X/val50.json configs/priors/scannetpp-train.json 0.80 > $D/at-val50-s55.log 2>&1 &
$PY $S9/scripts/attribution.py $S9/var/R/s55 $O/benchmark/gt_saga20_tr $T/spp-tr/saga_root $S9/tr.json configs/priors/scannetpp-train-ex45.json 0.80 > $D/at-tr45-s55.log 2>&1 &
wait
echo DIAGDONE

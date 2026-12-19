#!/bin/bash
set -u
W=/mnt/data/3dgs-research/project/work/scale; O=$W/outputs; X=$O/v50xfer; T=$O/teacher
S9=/home/hust/3dgs-research/runtime/s9tr; D=/home/hust/3dgs-research/runtime/s10mem; PY=$W/env-saga/bin/python
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
cd $W/saga-restart
$PY tools/malformed_split_merge.py --buckets $D/lb-val50.json --gt $X/gt_saga20_val50 --saga-root $X/xyzroot --cache $X/cache-S --scenes $X/val50.json --prior configs/priors/scannetpp-train.json --output $D/msm-val50.json > $D/msm-val50.log 2>&1 &
$PY tools/malformed_split_merge.py --buckets $D/lb-tr45.json --gt $O/benchmark/gt_saga20_tr --saga-root $T/spp-tr/saga_root --cache $S9/cache-S --scenes $S9/tr.json --prior configs/priors/scannetpp-train-ex45.json --output $D/msm-tr45.json > $D/msm-tr45.log 2>&1 &
wait
echo MSMDONE >> $D/msm-val50.log

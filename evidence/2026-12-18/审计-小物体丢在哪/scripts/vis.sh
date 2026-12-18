#!/bin/bash
set -u
W=/mnt/data/3dgs-research/project/work/scale; O=$W/outputs; X=$O/v50xfer; T=$O/teacher
S9=/home/hust/3dgs-research/runtime/s9tr; D=/home/hust/3dgs-research/runtime/s10mem; PY=$W/env-saga/bin/python
cd $W/saga-restart
$PY tools/small_visibility.py --buckets $D/lb-val50.json --gt $X/gt_saga20_val50 --saga-root $X/xyzroot --cache $X/cache-S --output $D/vis-val50.json > $D/vis-val50.log 2>&1 &
$PY tools/small_visibility.py --buckets $D/lb-tr45.json --gt $O/benchmark/gt_saga20_tr --saga-root $T/spp-tr/saga_root --cache $S9/cache-S --output $D/vis-tr45.json > $D/vis-tr45.log 2>&1 &
wait
echo VISDONE

#!/bin/bash
set -u
W=/mnt/data/3dgs-research/project/work/scale; O=$W/outputs; X=$O/v50xfer; T=$O/teacher
S9=/home/hust/3dgs-research/runtime/s9tr; D=/home/hust/3dgs-research/runtime/s10mem; PY=$W/env-saga/bin/python
cd $W/saga-restart
$PY tools/small_loss_buckets.py --predictions $X/B --gt $X/gt_saga20_val50 --saga-root $X/xyzroot --cache $X/cache-S --scenes $X/val50.json --output $D/lb-val50.json > $D/lb-val50.log 2>&1 &
$PY tools/small_loss_buckets.py --predictions $S9/B --gt $O/benchmark/gt_saga20_tr --saga-root $T/spp-tr/saga_root --cache $S9/cache-S --scenes $S9/tr.json --output $D/lb-tr45.json > $D/lb-tr45.log 2>&1 &
wait
echo LBDONE

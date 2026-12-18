#!/bin/bash
set -u
W=/mnt/data/3dgs-research/project/work/scale; O=$W/outputs; X=$O/v50xfer; T=$O/teacher
S9=/home/hust/3dgs-research/runtime/s9tr; D=/home/hust/3dgs-research/runtime/s10mem; PY=$W/env-saga/bin/python
cd $W/saga-restart
$PY tools/formation_headroom.py --buckets $D/lb-val50.json --predictions $X/B --gt $X/gt_saga20_val50 --saga-root $X/xyzroot --scenes $X/val50.json --min-mapped 0.80 --output $D/fh-val50.json > $D/fh-val50.log 2>&1 &
$PY tools/formation_headroom.py --buckets $D/lb-tr45.json --predictions $S9/B --gt $O/benchmark/gt_saga20_tr --saga-root $T/spp-tr/saga_root --scenes $S9/tr.json --min-mapped 0.80 --output $D/fh-tr45.json > $D/fh-tr45.log 2>&1 &
wait
echo FHDONE

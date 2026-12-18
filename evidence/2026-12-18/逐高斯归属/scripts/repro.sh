#!/bin/bash
# 重构后的合并（只用处理器、从缓存）复现已有基线 B：val50 42（取回的缓存）+ 新 45
set -u
W=/mnt/data/3dgs-research/project/work/scale; O=$W/outputs; X=$O/v50xfer; T=$O/teacher
S9=/home/hust/3dgs-research/runtime/s9tr; D=/home/hust/3dgs-research/runtime/s10mem; PY=$W/env-saga/bin/python
mkdir -p $D; cd $W/saga-restart
A="--lift project --overlap 0.3 --route size --df-score-scale 0.3 --protect-large --df-max-diag 100"
$PY tools/detect_first_3d.py --saga-root $X/xyzroot --scenes $X/val50.json --cache $X/cache-S --base $X/b0 $A --out $D/B-val50 > $D/repro-val50.log 2>&1 &
$PY tools/detect_first_3d.py --saga-root $T/spp-tr/saga_root --scenes $S9/tr.json --cache $S9/cache-S --base $T/spp-tr/b0 $A --out $D/B-tr45 > $D/repro-tr45.log 2>&1 &
wait
for s in $(python3 -c "import json; print(' '.join(json.load(open('$X/val50.json'))['scenes']))"); do cmp -s $D/B-val50/$s/output.json $X/B/$s/output.json || echo "val50 差异 $s"; done
for s in $(python3 -c "import json; print(' '.join(json.load(open('$S9/tr.json'))['scenes']))"); do cmp -s $D/B-tr45/$s/output.json $S9/B/$s/output.json || echo "tr45 差异 $s"; done
echo REPRODONE

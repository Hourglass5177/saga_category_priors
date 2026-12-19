#!/bin/bash
# 新 B（val50 均匀取帧，41 场景）上重量理想上限：分桶补理想实例、已找到的边界、逐高斯归属（只读，只用处理器）
set -u
W=/mnt/data/3dgs-research/project/work/scale; X=$W/outputs/v50xfer; S=/home/hust/3dgs-research/runtime/s11spread
R=$W/outputs/teacher/spp-v50sp/saga_root; D=$S/head; PY=$W/env-saga/bin/python
mkdir -p $D; cd $W/saga-restart
export OMP_NUM_THREADS=4
G="--gt $X/gt_saga20_val50 --saga-root $R --scenes $S/val50sp.json --min-mapped 0.80"
P="--prior configs/priors/scannetpp-train.json"
$PY tools/formation_headroom.py --buckets $S/eval/lb.json --predictions $S/B $G --output $D/fh.json > $D/fh.log 2>&1 &
$PY tools/boundary_headroom.py --predictions $S/B $G $P --output $D/bh.json > $D/bh.log 2>&1 &
$PY tools/member_headroom.py --predictions $S/B $G --cache $S/cache-S $P --output $D/mh.json > $D/mh.log 2>&1 &
wait
echo HEADDONE

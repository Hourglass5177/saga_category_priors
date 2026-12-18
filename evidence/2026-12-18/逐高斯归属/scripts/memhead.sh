#!/bin/bash
# val50 42 场景：逐高斯归属的空间测量（只读）
set -u
W=/mnt/data/3dgs-research/project/work/scale; X=$W/outputs/v50xfer; D=/home/hust/3dgs-research/runtime/s10mem
cd $W/saga-restart
$W/env-saga/bin/python tools/member_headroom.py --predictions $X/B --gt $X/gt_saga20_val50 --saga-root $X/xyzroot \
  --cache $X/cache-S --scenes $X/val50.json --prior configs/priors/scannetpp-train.json --min-mapped 0.80 \
  --output $D/mh-val50.json > $D/mh-val50.log 2>&1
echo "rc $?"
echo MHDONE

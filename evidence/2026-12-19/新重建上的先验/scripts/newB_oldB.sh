#!/bin/bash
# 描述性对比：均匀取帧的新 B 对比旧取帧（视频前 1200 帧）的旧 B，同 41 场景、同一份真值。只作协议说明，不算方法贡献。
W=/mnt/data/3dgs-research/project/work/scale; X=$W/outputs/v50xfer; S=/home/hust/3dgs-research/runtime/s11spread
cd $W/saga-restart
HF_HUB_OFFLINE=1 ../env-saga/bin/python tools/paired_bootstrap.py --method $S/B --base $X/B \
  --gt $X/gt_saga20_val50 --saga-root $W/outputs/teacher/spp-v50sp/saga_root --base-saga-root $X/xyzroot \
  --scenes $S/val50sp.json --min-mapped 0.80 --rounds 500 --output $S/eval/paired-newB-oldB.json

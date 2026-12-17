#!/bin/bash
# l40 上分对跑配对自助法：每个进程只载入 修边/基线/一个对照 三组，避免一次载入 9 组撑爆内存。
# 种子与场景数相同，所以每个进程的 500 次重采样完全一样，结果可以拼在一起。
set -u
W=/mnt/data/3dgs-research/project/work/scale; X=$W/outputs/v50xfer; PY=$W/env-saga/bin/python
export HF_HUB_OFFLINE=1
cd $W/saga-restart
G="--gt $X/gt_saga20_val50 --saga-root $X/xyzroot --scenes $X/val50.json --min-mapped 0.80"
$PY tools/eval_protocol.py --predictions $X/B $G --skip-strata --output $X/check-eval-base.json > $X/check-eval-base.log 2>&1; echo check $?
for n in g-shuffle0 g-shuffle1 g-shuffle2 g-agnostic g-quantile g-component g-oldprior; do
  while [ $(jobs -r | wc -l) -ge 3 ]; do sleep 10; done
  $PY tools/paired_bootstrap.py --method $X/R/g --base $X/B --control $n=$X/R/$n $G --rounds 500 --output $X/paired-$n.json > $X/paired-$n.log 2>&1 < /dev/null &
done
wait
echo PAIREDDONE

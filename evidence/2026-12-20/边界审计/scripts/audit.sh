#!/bin/bash
# 已找到小物体的边界审计 + IoU 变化 >= 0.1 的物体全部画图（只读，只用处理器）
set -u
W=/mnt/data/3dgs-research/project/work/scale; X=$W/outputs/v50xfer; S=/home/hust/3dgs-research/runtime/s11spread
R=$W/outputs/teacher/spp-v50sp/saga_root; PY=$W/env-saga/bin/python; D=$S/audit
mkdir -p $D; cd $W/saga-restart
export OMP_NUM_THREADS=6
$PY tools/found_boundary_audit.py --base $S/B --refined $S/R/s55 --gt $X/gt_saga20_val50 --saga-root $R --cache $S/cache-S \
  --scenes $S/val50sp.json --prior configs/priors/scannetpp-train.json --output $D/fba.json > $D/fba.log 2>&1 &
(cd $S && $PY scripts/viz_refine.py $S/B $S/R/s55 $X/gt_saga20_val50 $R $W/outputs/benchmark/scenes_half_val50sp \
  $S/val50sp.json $D/viz 0.1 > $D/viz.log 2>&1) &
wait
echo AUDITDONE

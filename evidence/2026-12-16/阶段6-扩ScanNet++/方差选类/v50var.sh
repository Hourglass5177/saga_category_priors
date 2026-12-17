#!/bin/bash
# 按方差选类修边：先做一致性检查，再跑 5 组配置（修边 + 评测）。在 l40 上只用处理器。
set -u
W=/mnt/data/3dgs-research/project/work/scale; X=$W/outputs/v50xfer; PY=$W/env-saga/bin/python
export HF_HUB_OFFLINE=1
cd $W/saga-restart
G="--gt $X/gt_saga20_val50 --saga-root $X/xyzroot --scenes $X/val50.json --min-mapped 0.80"
P="--saga-root $X/xyzroot --prior configs/priors/scannetpp-train.json"
FIX="--layer-guard --tau 1.5 --margin 0.02 --rescore 1 --fill background --grow-steps 1"
# 一致性：不给新参数，2 个场景与已有 R/g 逐字节一致
$PY -c "import json; json.dump({'scenes': ['09c1414f1b', '0d2ee665be']}, open('$X/two.json', 'w'))"
$PY tools/prior_refine.py --predictions $X/B --out $X/R2/same $P --scenes $X/two.json $FIX --size class > $X/R2-same.log 2>&1
for s in 09c1414f1b 0d2ee665be; do cmp -s $X/R2/same/$s/output.json $X/R/g/$s/output.json && echo "same $s ok" || echo "same $s DIFF"; done
run() {  # $1 名称，其余为额外参数
  n=$1; shift
  $PY tools/prior_refine.py --predictions $X/B --out $X/R2/$n $P --scenes $X/val50.json $FIX "$@" > $X/R2-$n.log 2>&1 \
    && $PY tools/eval_protocol.py --predictions $X/R2/$n $G --skip-strata --output $X/eval2-$n.json > $X/eval2-$n.log 2>&1
  echo "$n $?"
}
run s35 --size class --stable-std 0.35 &
run s45 --size class --stable-std 0.45 &
run s55 --size class --stable-std 0.55 &
run s55-p10 --size class --stable-std 0.55 --plausible 1.0 &
run s55-p15 --size class --stable-std 0.55 --plausible 1.5 &
wait
echo VARDONE

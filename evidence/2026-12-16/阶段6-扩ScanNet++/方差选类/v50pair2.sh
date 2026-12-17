#!/bin/bash
# 选中配置的对照（打乱 ×3、类无关，参数相同）+ 配对自助法（每进程三组，最多 2 个并行）
# 用法：bash v50pair2.sh <选中配置名> <该配置的额外参数...>
set -u
W=/mnt/data/3dgs-research/project/work/scale; X=$W/outputs/v50xfer; PY=$W/env-saga/bin/python
export HF_HUB_OFFLINE=1
cd $W/saga-restart
N=$1; shift; EXTRA="$*"
G="--gt $X/gt_saga20_val50 --saga-root $X/xyzroot --scenes $X/val50.json --min-mapped 0.80"
P="--saga-root $X/xyzroot --prior configs/priors/scannetpp-train.json --scenes $X/val50.json"
FIX="--layer-guard --tau 1.5 --margin 0.02 --rescore 1 --fill background --grow-steps 1"
ctl() {  # $1 对照名，其余为 --size 等参数
  c=$1; shift
  $PY tools/prior_refine.py --predictions $X/B --out $X/R2/$N-$c $P $FIX $EXTRA "$@" > $X/R2-$N-$c.log 2>&1 \
    && $PY tools/eval_protocol.py --predictions $X/R2/$N-$c $G --skip-strata --output $X/eval2-$N-$c.json > $X/eval2-$N-$c.log 2>&1
  echo "ctl $c $?"
}
ctl shuffle0 --size shuffle --seed 0 &
ctl shuffle1 --size shuffle --seed 1 &
ctl shuffle2 --size shuffle --seed 2 &
ctl agnostic --size agnostic &
wait
pair() {  # $1 对照名；每个结果里同时含"修边减基线"
  c=$1; out=$X/paired2-$N-$c
  $PY tools/paired_bootstrap.py --method $X/R2/$N --base $X/B --control $c=$X/R2/$N-$c $G --rounds 500 --output $out.json > $out.log 2>&1 < /dev/null
  echo "pair $c $?"
}
for c in shuffle0 shuffle1 shuffle2 agnostic; do
  while [ $(jobs -r | wc -l) -ge 2 ]; do sleep 10; done
  pair $c &
done
wait
echo PAIR2DONE

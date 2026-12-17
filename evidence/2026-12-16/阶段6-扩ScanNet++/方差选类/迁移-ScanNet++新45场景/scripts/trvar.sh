#!/bin/bash
# 新 45 个场景：等基线 B 合并完 → 基线评测 + 按方差选类修边（t=0.55）+ 打乱 ×3、类无关对照 → 配对自助法
set -u
W=/mnt/data/3dgs-research/project/work/scale; O=$W/outputs; T=$O/teacher; L=$O/benchmark/logs_tr
S9=/home/hust/3dgs-research/runtime/s9tr; X=$S9/var; PY=$W/env-saga/bin/python
export HF_HUB_OFFLINE=1
mkdir -p $X; cd $W/saga-restart
until grep -q POSTDONE $L/post.out; do sleep 60; done
grep -q "merge 0" $L/post.out || { echo "合并失败"; echo VARDONE; exit 1; }
G="--gt $O/benchmark/gt_saga20_tr --saga-root $T/spp-tr/saga_root --scenes $S9/tr.json --min-mapped 0.80"
P="--saga-root $T/spp-tr/saga_root --prior configs/priors/scannetpp-train-ex45.json --scenes $S9/tr.json"
FIX="--layer-guard --tau 1.5 --margin 0.02 --rescore 1 --fill background --grow-steps 1 --stable-std 0.55"
$PY tools/eval_protocol.py --predictions $S9/B $G --skip-strata --output $X/eval-base.json > $X/eval-base.log 2>&1 &
arm() {  # $1 名称，其余为 --size 等参数
  n=$1; shift
  $PY tools/prior_refine.py --predictions $S9/B --out $X/R/$n $P $FIX "$@" > $X/R-$n.log 2>&1 \
    && $PY tools/eval_protocol.py --predictions $X/R/$n $G --skip-strata --output $X/eval-$n.json > $X/eval-$n.log 2>&1
  echo "arm $n $?"
}
arm s55 --size class &
arm shuffle0 --size shuffle --seed 0 &
arm shuffle1 --size shuffle --seed 1 &
arm shuffle2 --size shuffle --seed 2 &
arm agnostic --size agnostic &
wait
echo "base eval $([ -s $X/eval-base.json ] && echo ok || echo missing)"
pair() {
  c=$1; out=$X/paired-$c
  $PY tools/paired_bootstrap.py --method $X/R/s55 --base $S9/B --control $c=$X/R/$c $G --rounds 500 --output $out.json > $out.log 2>&1 < /dev/null
  echo "pair $c $?"
}
for c in shuffle0 agnostic shuffle1 shuffle2; do
  while [ $(jobs -r | wc -l) -ge 2 ]; do sleep 10; done
  pair $c &
done
wait
echo VARDONE

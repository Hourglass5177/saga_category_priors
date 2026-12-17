#!/bin/bash
# 新 50 场景测试集：基线 B、定版先验修边（g-t1.5-r1-s1）与 6 个对照，评测 + 一次配对自助法。
# 评测对齐线 0.80（用户保留 27dd4da69e，0.840；ac48a9b736 0.787 已从名单剔除）。与 v50refine.sh 的区别只有先验文件：主结果改用"只用官方训练集"重建的 configs/priors/scannetpp-train.json
# （旧 scannetpp-v3-holdout.json 无法核实是否含 val50 标注）；旧先验另跑一档 g-oldprior 作对照。修边参数不变。
set -u
W=/mnt/data/3dgs-research/project/work/scale; O=$W/outputs; T=$O/teacher; L=$O/benchmark/logs_val50
S8=/home/hust/3dgs-research/runtime/s8val50; PY=$W/env-saga/bin/python
export HF_HUB_OFFLINE=1
cd $W/saga-restart
until grep -q POSTDONE $L/post.out; do sleep 120; done
G="--gt $O/benchmark/gt_saga20_val50 --saga-root $T/spp-v50/saga_root --scenes $S8/val50.json --min-mapped 0.80"
P="--saga-root $T/spp-v50/saga_root --scenes $S8/val50.json --prior configs/priors/scannetpp-train.json"
POLD="--saga-root $T/spp-v50/saga_root --scenes $S8/val50.json --prior configs/priors/scannetpp-v3-holdout.json"
FIX="--layer-guard --tau 1.5 --margin 0.02 --rescore 1 --fill background --grow-steps 1"
run_jobs() { while read -r line; do while [ $(jobs -r | wc -l) -ge 6 ]; do sleep 5; done; bash -c "$line" < /dev/null & done < $1; wait; }
rm -f $S8/jobs-refine
echo "$PY tools/eval_protocol.py --predictions $S8/B $G --skip-strata --output $S8/eval-base.json > $S8/eval-base.log 2>&1; echo eval base \$?" >> $S8/jobs-refine
for c in "g --size class" "g-shuffle0 --size shuffle --seed 0" "g-shuffle1 --size shuffle --seed 1" "g-shuffle2 --size shuffle --seed 2" \
         "g-agnostic --size agnostic" "g-quantile --size quantile" "g-component --size component"; do
  set -- $c; n=$1; shift
  echo "$PY tools/prior_refine.py --predictions $S8/B --out $S8/R/$n $P $FIX $* > $S8/refine-$n.log 2>&1 && $PY tools/eval_protocol.py --predictions $S8/R/$n $G --skip-strata --output $S8/eval-$n.json > $S8/eval-$n.log 2>&1; echo $n \$?" >> $S8/jobs-refine
done
echo "$PY tools/prior_refine.py --predictions $S8/B --out $S8/R/g-oldprior $POLD $FIX --size class > $S8/refine-g-oldprior.log 2>&1 && $PY tools/eval_protocol.py --predictions $S8/R/g-oldprior $G --skip-strata --output $S8/eval-g-oldprior.json > $S8/eval-g-oldprior.log 2>&1; echo g-oldprior \$?" >> $S8/jobs-refine
run_jobs $S8/jobs-refine
C=""; for n in g-shuffle0 g-shuffle1 g-shuffle2 g-agnostic g-quantile g-component g-oldprior; do C="$C --control $n=$S8/R/$n"; done
$PY tools/paired_bootstrap.py --method $S8/R/g --base $S8/B $C $G --rounds 500 --output $S8/paired-g.json > $S8/paired-g.log 2>&1
echo "paired $?"
echo REFINEDONE

#!/bin/bash
# 新重建（整段均匀取帧）上套用类别先验：评测新基线 B、分桶；按方差选类修边（s55，参数与 val50 定版相同）
# + 打乱先验 x3、类无关先验；配对自助法 500 轮（每进程三组，最多 2 个并行）。只用处理器。
set -u
W=/mnt/data/3dgs-research/project/work/scale; O=$W/outputs; X=$O/v50xfer; T=$O/teacher/spp-v50sp
S=/home/hust/3dgs-research/runtime/s11spread; PY=$W/env-saga/bin/python
export HF_HUB_OFFLINE=1
cd $W/saga-restart
SC=$S/val50sp.json
G="--gt $X/gt_saga20_val50 --saga-root $T/saga_root --scenes $SC --min-mapped 0.80"
P="--saga-root $T/saga_root --prior configs/priors/scannetpp-train.json --scenes $SC"
FIX="--layer-guard --tau 1.5 --margin 0.02 --rescore 1 --fill background --grow-steps 1"
mkdir -p $S/R $S/eval
# 1. 新基线 B 评测 + 分桶（诊断用）
$PY tools/eval_protocol.py --predictions $S/B $G --skip-strata --output $S/eval/B.json > $S/eval/B.log 2>&1; echo "evalB $?"
$PY tools/small_loss_buckets.py --predictions $S/B --gt $X/gt_saga20_val50 --saga-root $T/saga_root --cache $S/cache-S \
  --scenes $SC --output $S/eval/lb.json > $S/eval/lb.log 2>&1 &
# 2. 修边 + 对照
arm() {  # $1 名称，其余参数
  n=$1; shift
  $PY tools/prior_refine.py --predictions $S/B --out $S/R/$n $P $FIX --stable-std 0.55 "$@" > $S/R/$n.log 2>&1 \
    && $PY tools/eval_protocol.py --predictions $S/R/$n $G --skip-strata --output $S/eval/$n.json > $S/eval/$n.log 2>&1
  echo "arm $n $?"
}
arm s55 --size class &
arm s55-shuffle0 --size shuffle --seed 0 &
arm s55-shuffle1 --size shuffle --seed 1 &
arm s55-shuffle2 --size shuffle --seed 2 &
arm s55-agnostic --size agnostic &
wait
# 3. 配对自助法：修边 vs 新基线 B，以及 vs 各对照
pair() {
  c=$1; out=$S/eval/paired-s55-$c
  $PY tools/paired_bootstrap.py --method $S/R/s55 --base $S/B --control $c=$S/R/s55-$c $G --rounds 500 --output $out.json > $out.log 2>&1 < /dev/null
  echo "pair $c $?"
}
for c in shuffle0 shuffle1 shuffle2 agnostic; do
  while [ $(jobs -r | wc -l) -ge 2 ]; do sleep 10; done
  pair $c &
done
wait
echo PRIORDONE

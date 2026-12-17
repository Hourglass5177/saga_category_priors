#!/bin/bash
# 迁移：按方差选类修边（--stable-std 0.55，新先验 scannetpp-train.json）在旧 ScanNet++ 10 场景（dev 5 + holdout 5）上跑一次，
# 配打乱 ×3、类无关，合并成 10 场景做配对自助法 500 轮。只用 CPU。arm 里后给的 --prior 覆盖 rh.sh 默认的旧先验。
source /tmp/rh.sh
FIX="--layer-guard --tau 1.5 --margin 0.02 --rescore 1 --fill background --grow-steps 1 --stable-std 0.55 --prior configs/priors/scannetpp-train.json"
J=$S7/jobs-pp10var; rm -f $J
for s in dev holdout; do
  for c in "s55 --size class" "s55-shuffle0 --size shuffle --seed 0" "s55-shuffle1 --size shuffle --seed 1" \
           "s55-shuffle2 --size shuffle --seed 2" "s55-agnostic --size agnostic"; do
    set -- $c; n=$1; shift; echo "arm B pp $s $n $FIX $*" >> $J
  done
done
run_jobs $J
for a in base s55 s55-shuffle0 s55-shuffle1 s55-shuffle2 s55-agnostic; do
  mkdir -p $S7/Bpp10/$a
  for s in dev holdout; do
    if [ $a = base ]; then src=$(base B pp $s); else src=$S7/Bpp$s/$a; fi
    for d in $src/*/; do ln -sfn $d $S7/Bpp10/$a/$(basename $d); done
  done
done
G10=$(geo pp all)
for a in base s55 s55-shuffle0 s55-shuffle1 s55-shuffle2 s55-agnostic; do
  $PY tools/eval_protocol.py --predictions $S7/Bpp10/$a $G10 --skip-strata --output $S7/eval-Bpp10-$a.json > $S7/eval-Bpp10-$a.log 2>&1; echo "eval10 $a $?"
done
C=""; for a in s55-shuffle0 s55-shuffle1 s55-shuffle2 s55-agnostic; do C="$C --control $a=$S7/Bpp10/$a"; done
$PY tools/paired_bootstrap.py --method $S7/Bpp10/s55 --base $S7/Bpp10/base $C $G10 --rounds 500 --output $S7/paired-pp10var.json > $S7/paired-pp10var.log 2>&1
echo "paired $?"
echo PP10VARDONE

#!/bin/bash
# 迁移：按方差选类修边（--stable-std 0.55，同一规则）在 ScanNet holdout 24 场景上跑一次，配打乱 ×3、类无关，配对自助法 500 轮。只用 CPU。
source /tmp/rh.sh
FIX="--layer-guard --tau 1.5 --margin 0.02 --rescore 1 --fill background --grow-steps 1 --stable-std 0.55"
J=$S7/jobs-snvar; rm -f $J
for c in "s55 --size class" "s55-shuffle0 --size shuffle --seed 0" "s55-shuffle1 --size shuffle --seed 1" \
         "s55-shuffle2 --size shuffle --seed 2" "s55-agnostic --size agnostic"; do
  set -- $c; n=$1; shift; echo "arm B sn holdout $n $FIX $*" >> $J
done
run_jobs $J
C=""; for n in s55-shuffle0 s55-shuffle1 s55-shuffle2 s55-agnostic; do C="$C --control $n=$S7/Bsnholdout/$n"; done
$PY tools/paired_bootstrap.py --method $S7/Bsnholdout/s55 --base $(base B sn holdout) $C $(geo sn holdout) --rounds 500 --output $S7/paired-snvar.json > $S7/paired-snvar.log 2>&1
echo "paired $?"
echo SNVARDONE

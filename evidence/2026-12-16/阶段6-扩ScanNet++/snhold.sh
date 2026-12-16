#!/bin/bash
# ScanNet holdout 24 场景（通用数据集那一行）：定版先验修边 g-t1.5-r1-s1 与 6 个对照只跑一次 + 配对自助法 500 轮。只用 CPU。
source /tmp/rh.sh
FIX="--layer-guard --tau 1.5 --margin 0.02 --rescore 1 --fill background --grow-steps 1"
J=$S7/jobs-snhold; rm -f $J
echo "arm B sn holdout base" >> $J
for c in "g --size class" "g-shuffle0 --size shuffle --seed 0" "g-shuffle1 --size shuffle --seed 1" "g-shuffle2 --size shuffle --seed 2" \
         "g-agnostic --size agnostic" "g-quantile --size quantile" "g-component --size component"; do
  set -- $c; n=$1; shift; echo "arm B sn holdout $n $FIX $*" >> $J
done
run_jobs $J
C=""; for n in g-shuffle0 g-shuffle1 g-shuffle2 g-agnostic g-quantile g-component; do C="$C --control $n=$S7/Bsnholdout/$n"; done
$PY tools/paired_bootstrap.py --method $S7/Bsnholdout/g --base $(base B sn holdout) $C $(geo sn holdout) --rounds 500 --output $S7/paired-snhold-g.json > $S7/paired-snhold-g.log 2>&1
echo "paired $?"
echo SNHOLDDONE

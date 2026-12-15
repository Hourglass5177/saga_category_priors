# stage 4 fix round: routing. Grid chosen before any run; selection on ScanNet dev only:
#   among arms with dev overall >= t1 B0 dev overall, the highest dev small mAP (ScanNet++ dev reported alongside).
# Then each holdout is run once with all arms (the selected one is the frozen result, the others are ablations).
W=/mnt/data/3dgs-research/project/work/scale; T=$W/outputs/teacher; R=/home/hust/3dgs-research/runtime/ovd2d; S4=/home/hust/3dgs-research/runtime/s4proj; S3=/home/hust/3dgs-research/runtime/s3vlm
export HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd $W/saga-restart; PY=$W/env-saga/bin/python
B=/home/hust/3dgs-research/runtime/teacher/sn-t1/b0
evsn() { $PY tools/eval_protocol.py --predictions $1 --gt $W/outputs/gt --saga-root $T/sn-t1/saga_root --scenes $S4/sn-$2.json --skip-strata ${4:+--bootstrap $4} --output $S4/eval-sn$2-$3.json > $S4/eval-sn$2-$3.log 2>&1; echo "eval sn$2 $3 $?"; }
evpp() { $PY tools/eval_protocol.py --predictions $1 --gt $W/outputs/benchmark/gt_saga20 --saga-root $T/spp-t1h/saga_root --scenes $R/$2.json --min-mapped 0.85 --skip-strata ${4:+--bootstrap $4} --output $S4/eval-pp$2-$3.json > $S4/eval-pp$2-$3.log 2>&1; echo "eval pp$2 $3 $?"; }
ARMS="c0.886-k0 c0.886-k0.5 c1.33-k0 c1.33-k0.5 c100-k0 c100-k0.5"
flags() { c=${1%-k*}; c=${c#c}; k=${1#*-k}; echo "--df-max-diag $c $( [ $k != 0 ] && echo --base-small-keep $k )"; }
SN="--pred $R/sn/S --saga-root $T/sn-t1/saga_root --sh-degree 0 --lift project --overlap 0.3 --route size"
PP="--pred $R/S --saga-root $T/spp-t1h/saga_root --lift project --overlap 0.3 --route size --base $T/spp-t1h/b0"
# dev
$PY tools/detect_first_3d.py $SN --scenes $S4/sn-dev.json --cache $S4/cache-sn-S-project 2>&1 | grep -c lifted
evsn $B dev base
for a in $ARMS; do
  $PY tools/detect_first_3d.py $SN --scenes $S4/sn-dev.json --cache $S4/cache-sn-S-project --base $B $(flags $a) --out $S4/sndev/$a > /dev/null 2>&1; evsn $S4/sndev/$a dev $a
  $PY tools/detect_first_3d.py $PP --scenes $R/dev.json --cache $S3/cache-Sp $(flags $a) --out $S4/ppdev/$a > /dev/null 2>&1; evpp $S4/ppdev/$a dev $a
done
PICK=$(python3 -c "
import json
S4=\"$S4\"; v=lambda f,k: json.load(open(f))[k][\"value\"]
base=v(f\"{S4}/eval-sndev-base.json\",\"overall\")
ok=[(v(f\"{S4}/eval-sndev-{a}.json\",\"small\"),a) for a in \"$ARMS\".split() if v(f\"{S4}/eval-sndev-{a}.json\",\"overall\")>=base]
print(max(ok)[1] if ok else \"c0.886-k0\")")
echo "selected on ScanNet dev: $PICK"
# holdout, once
for a in $ARMS; do
  $PY tools/detect_first_3d.py $SN --scenes $S4/sn-holdout.json --cache $S4/cache-sn-S-project --base $B $(flags $a) --out $S4/snhold/$a > /dev/null 2>&1
  $PY tools/detect_first_3d.py $PP --scenes $R/holdout.json --cache $S3/cache-Sp $(flags $a) --out $S4/pphold/$a > /dev/null 2>&1
  if [ $a = $PICK ]; then evsn $S4/snhold/$a holdout $a 200; evpp $S4/pphold/$a holdout $a 200; else evsn $S4/snhold/$a holdout $a; evpp $S4/pphold/$a holdout $a; fi
done
echo ROUTEDONE

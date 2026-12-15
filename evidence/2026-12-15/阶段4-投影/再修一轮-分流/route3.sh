# route3 = route2 plus arms s-* (--df-score-scale 0.3: detection-first ranked after every base instance); added after seeing p-c0.886-k0 on dev only
# fix round, grid extended on dev only (first grid: no arm kept ScanNet dev overall >= t1 B0; large objects were cut).
# Added arms: --protect-large (detection-first only adds, never takes Gaussians of a large base instance).
# Selection over all 12 arms, ScanNet dev only: among arms with dev overall >= t1 B0 dev overall, highest dev small mAP.
# If none qualifies the fix round has no change and no holdout is run. Otherwise both holdouts once, selected arm only.
W=/mnt/data/3dgs-research/project/work/scale; T=$W/outputs/teacher; R=/home/hust/3dgs-research/runtime/ovd2d; S4=/home/hust/3dgs-research/runtime/s4proj; S3=/home/hust/3dgs-research/runtime/s3vlm
export HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd $W/saga-restart; PY=$W/env-saga/bin/python
B=/home/hust/3dgs-research/runtime/teacher/sn-t1/b0
evsn() { $PY tools/eval_protocol.py --predictions $1 --gt $W/outputs/gt --saga-root $T/sn-t1/saga_root --scenes $S4/sn-$2.json --skip-strata ${4:+--bootstrap $4} --output $S4/eval-sn$2-$3.json > $S4/eval-sn$2-$3.log 2>&1; echo "eval sn$2 $3 $?"; }
evpp() { $PY tools/eval_protocol.py --predictions $1 --gt $W/outputs/benchmark/gt_saga20 --saga-root $T/spp-t1h/saga_root --scenes $R/$2.json --min-mapped 0.85 --skip-strata ${4:+--bootstrap $4} --output $S4/eval-pp$2-$3.json > $S4/eval-pp$2-$3.log 2>&1; echo "eval pp$2 $3 $?"; }
NEW="p-c0.886-k0.5 p-c1.33-k0 p-c1.33-k0.5 p-c100-k0 p-c100-k0.5 s-p-c0.886-k0 s-p-c0.886-k0.5 s-p-c1.33-k0 s-p-c1.33-k0.5 s-p-c100-k0 s-p-c100-k0.5"
ALL="c0.886-k0 c0.886-k0.5 c1.33-k0 c1.33-k0.5 c100-k0 c100-k0.5 p-c0.886-k0 $NEW"
flags() { a=$1; p=""; case $a in s-*) p="--df-score-scale 0.3"; a=${a#s-};; esac; case $a in p-*) p="$p --protect-large"; a=${a#p-};; esac; c=${a%-k*}; c=${c#c}; k=${a#*-k}; echo "$p --df-max-diag $c $( [ $k != 0 ] && echo --base-small-keep $k )"; }
SN="--pred $R/sn/S --saga-root $T/sn-t1/saga_root --sh-degree 0 --lift project --overlap 0.3 --route size --base $B --cache $S4/cache-sn-S-project"
PP="--pred $R/S --saga-root $T/spp-t1h/saga_root --lift project --overlap 0.3 --route size --base $T/spp-t1h/b0 --cache $S3/cache-Sp"
for a in $NEW; do
  $PY tools/detect_first_3d.py $SN --scenes $S4/sn-dev.json $(flags $a) --out $S4/sndev/$a > /dev/null 2>&1; evsn $S4/sndev/$a dev $a
  $PY tools/detect_first_3d.py $PP --scenes $R/dev.json $(flags $a) --out $S4/ppdev/$a > /dev/null 2>&1; evpp $S4/ppdev/$a dev $a
done
PICK=$(python3 -c "
import json
S4=\"$S4\"; v=lambda f,k: json.load(open(f))[k][\"value\"]
base=v(f\"{S4}/eval-sndev-base.json\",\"overall\")
ok=[(v(f\"{S4}/eval-sndev-{a}.json\",\"small\"),a) for a in \"$ALL\".split() if v(f\"{S4}/eval-sndev-{a}.json\",\"overall\")>=base]
print(max(ok)[1] if ok else \"none\")")
echo "selected on ScanNet dev: $PICK"
if [ $PICK != none ]; then
  $PY tools/detect_first_3d.py $SN --scenes $S4/sn-holdout.json $(flags $PICK) --out $S4/snhold/$PICK > /dev/null 2>&1; evsn $S4/snhold/$PICK holdout $PICK 200
  $PY tools/detect_first_3d.py $PP --scenes $R/holdout.json $(flags $PICK) --out $S4/pphold/$PICK > /dev/null 2>&1; evpp $S4/pphold/$PICK holdout $PICK 200
fi
echo ROUTEDONE

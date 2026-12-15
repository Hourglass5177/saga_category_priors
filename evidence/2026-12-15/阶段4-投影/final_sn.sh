# stage 4 frozen run on ScanNet holdout (24 scenes): config chosen on ScanNet++ dev = project lift, overlap 0.3, size route
W=/mnt/data/3dgs-research/project/work/scale; T=$W/outputs/teacher; R=/home/hust/3dgs-research/runtime/ovd2d; S4=/home/hust/3dgs-research/runtime/s4proj
export HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd $W/saga-restart; PY=$W/env-saga/bin/python
B=/home/hust/3dgs-research/runtime/teacher/sn-t1/b0; SC=$S4/sn-holdout.json
ev() {  # arm-dir name [bootstrap]
  $PY tools/eval_protocol.py --predictions $1 --gt $W/outputs/gt --saga-root $T/sn-t1/saga_root --scenes $SC --skip-strata ${3:+--bootstrap $3} --output $S4/eval-sn-$2.json > $S4/eval-sn-$2.log 2>&1; echo "eval $2 $?"
}
D="--pred $R/sn/S --saga-root $T/sn-t1/saga_root --sh-degree 0 --scenes $SC"
$PY tools/detect_first_3d.py $D --lift project --cache $S4/cache-sn-S-project 2>&1 | grep lifted
$PY tools/detect_first_3d.py $D --lift project --cache $S4/cache-sn-S-project --overlap 0.3 --out $S4/sn/main-size --base $B --route size 2>&1 | grep -c instances
$PY tools/detect_first_3d.py $D --lift project --cache $S4/cache-sn-S-project --overlap 0.3 --out $S4/sn/main-only > /dev/null 2>&1
$PY tools/detect_first_3d.py $D --lift project --cache $S4/cache-sn-S-project --link consensus --consensus 0.7 --out $S4/sn/cons-size --base $B --route size > /dev/null 2>&1
ev $B base 200; ev $S4/sn/main-size main-size 200
ev $S4/sn/main-only main-only; ev $S4/sn/cons-size cons-size
$PY tools/detect_first_3d.py $D --lift weighted --cache $S4/cache-sn-S-weighted 2>&1 | grep -c lifted
$PY tools/detect_first_3d.py $D --lift weighted --cache $S4/cache-sn-S-weighted --overlap 0.3 --out $S4/sn/weighted-size --base $B --route size > /dev/null 2>&1
ev $S4/sn/weighted-size weighted-size
echo SNDONE

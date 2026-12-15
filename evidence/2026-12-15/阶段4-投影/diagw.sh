W=/mnt/data/3dgs-research/project/work/scale; T=$W/outputs/teacher; R=/home/hust/3dgs-research/runtime/ovd2d; S4=/home/hust/3dgs-research/runtime/s4proj
export HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd $W/saga-restart; PY=$W/env-saga/bin/python
ev() { $PY tools/eval_protocol.py --predictions $S4/$1/$2 --gt $W/outputs/benchmark/gt_saga20 --saga-root $T/spp-t1h/saga_root --scenes $R/$1.json --min-mapped 0.85 --skip-strata --output $S4/eval-$1-$2.json > $S4/eval-$1-$2.log 2>&1; echo "eval $1 $2 $?"; }
G="--gt-masks $R/masks_all --saga-root $T/spp-t1h/saga_root"
L=weighted; C=$S4/cache-GT-$L
$PY tools/detect_first_3d.py $G --lift $L --scenes $R/all.json --cache $C 2>&1 | grep lifted
for split in dev holdout; do
  $PY tools/detect_first_3d.py $G --lift $L --scenes $R/$split.json --cache $C --out $S4/$split/GT-$L-ovl --overlap 0.3 > /dev/null 2>&1
  $PY tools/detect_first_3d.py $G --lift $L --scenes $R/$split.json --cache $C --out $S4/$split/GT-$L-gt --group gt > /dev/null 2>&1
  ev $split GT-$L-ovl; ev $split GT-$L-gt
done
$PY $S4/member_diag.py $C $W/outputs/benchmark/gt_saga20 $R/masks_all $R/dev.json $S4/member-dev-weighted.json
echo WDONE

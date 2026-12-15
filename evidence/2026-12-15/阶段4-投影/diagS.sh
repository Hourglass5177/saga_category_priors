W=/mnt/data/3dgs-research/project/work/scale; T=$W/outputs/teacher; R=/home/hust/3dgs-research/runtime/ovd2d; S4=/home/hust/3dgs-research/runtime/s4proj
export HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd $W/saga-restart; PY=$W/env-saga/bin/python
ev() { $PY tools/eval_protocol.py --predictions $S4/$1/$2 --gt $W/outputs/benchmark/gt_saga20 --saga-root $T/spp-t1h/saga_root --scenes $R/$1.json --min-mapped 0.85 --skip-strata --output $S4/eval-$1-$2.json > $S4/eval-$1-$2.log 2>&1; echo "eval $1 $2 $?"; }
D="--pred $R/S --oracle-match $R/masks_all --saga-root $T/spp-t1h/saga_root --lift project"
C=$S4/cache-S-project
$PY tools/detect_first_3d.py $D --scenes $R/dev.json --cache $C 2>&1 | grep lifted
$PY tools/detect_first_3d.py $D --scenes $R/dev.json --cache $C --out $S4/dev/S-project-ovl --overlap 0.3 > /dev/null 2>&1
$PY tools/detect_first_3d.py $D --scenes $R/dev.json --cache $C --out $S4/dev/S-project-gt --group gt > /dev/null 2>&1
$PY tools/detect_first_3d.py $D --scenes $R/dev.json --cache $C --out $S4/dev/S-project-cons0.9 --link consensus --consensus 0.9 > /dev/null 2>&1
for a in S-project-ovl S-project-gt S-project-cons0.9; do ev dev $a; done
echo SDONE

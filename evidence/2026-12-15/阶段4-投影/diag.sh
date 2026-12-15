# stage 4 step 1: split the 2D->3D loss into association vs membership with GT masks; plus step 2 arms on dev
W=/mnt/data/3dgs-research/project/work/scale; T=$W/outputs/teacher; R=/home/hust/3dgs-research/runtime/ovd2d; S4=/home/hust/3dgs-research/runtime/s4proj
export HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd $W/saga-restart; PY=$W/env-saga/bin/python
ev() {  # split arm
  $PY tools/eval_protocol.py --predictions $S4/$1/$2 --gt $W/outputs/benchmark/gt_saga20 --saga-root $T/spp-t1h/saga_root --scenes $R/$1.json --min-mapped 0.85 --skip-strata --output $S4/eval-$1-$2.json > $S4/eval-$1-$2.log 2>&1; echo "eval $1 $2 $?"
}
G="--gt-masks $R/masks_all --saga-root $T/spp-t1h/saga_root"
PRIOR="--size-prior configs/priors/scannetpp-v3-holdout.json"
for L in project weighted; do
  C=$S4/cache-GT-$L
  $PY tools/detect_first_3d.py $G --lift $L --scenes $R/all.json --cache $C 2>&1 | grep lifted
  for split in dev holdout; do
    $PY tools/detect_first_3d.py $G --lift $L --scenes $R/$split.json --cache $C --out $S4/$split/GT-$L-ovl --overlap 0.3 > /dev/null 2>&1
    $PY tools/detect_first_3d.py $G --lift $L --scenes $R/$split.json --cache $C --out $S4/$split/GT-$L-gt --group gt > /dev/null 2>&1
    ev $split GT-$L-ovl; ev $split GT-$L-gt
  done
  for t in 0.7 0.9; do
    $PY tools/detect_first_3d.py $G --lift $L --scenes $R/dev.json --cache $C --out $S4/dev/GT-$L-cons$t --link consensus --consensus $t $PRIOR 2>&1 | grep -i error
    $PY tools/detect_first_3d.py $G --lift $L --scenes $R/dev.json --cache $C --out $S4/dev/GT-$L-cons$t-np --link consensus --consensus $t 2>&1 | grep -i error
    ev dev GT-$L-cons$t; ev dev GT-$L-cons$t-np
  done
done
echo DIAGDONE
(停在 weighted 视角共识 0.9 两档：0.7 档已是负结果，0.9 档不再需要，手动停止)

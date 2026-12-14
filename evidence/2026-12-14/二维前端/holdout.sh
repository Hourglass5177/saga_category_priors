# after each front-end finishes in run.sh, evaluate it on the holdout scenes (and S/G on dev in full)
W=/mnt/data/3dgs-research/project/work/scale; T=$W/outputs/teacher; R=/home/hust/3dgs-research/runtime/ovd2d
cd $W/saga-restart
ev() {  # name split [extra]
  $W/env-saga/bin/python tools/mask_recall_2d.py --object-masks $R/masks_all --saga-root $T/spp-t1h/saga_root \
    --pred $R/$1 --scenes $R/$2.json --output $R/eval/$1-$2.json "${@:3}" > $R/logs/$1-$2-eval.log 2>&1; echo "$1 $2 $?"
}
ev base holdout
python3 $R/union.py $R/base $R/G $R/BG; ev BG holdout; ev G holdout
until grep -q "S eval" $R/run.log; do sleep 120; done; ev S holdout
until grep -q "R eval" $R/run.log; do sleep 300; done; ev R holdout
until grep -q "QUEUEDONE" $R/run.log; do sleep 300; done; ev V holdout --name-map $R/name_map.json
echo HOLDOUTDONE

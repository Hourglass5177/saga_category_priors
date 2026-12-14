# stage 1 prep: format parity (baseline via --work and via JSON --pred) then GT maps with large objects
set -u
W=/mnt/data/3dgs-research/project/work/scale; T=$W/outputs/teacher; R=/home/hust/3dgs-research/runtime/ovd2d
PY=$W/env-saga/bin/python
cd $W/saga-restart
ALL="618310ed87 6855e1ac32 69922a42d8 80ffca8a48 8e6ff28354 4e0b8cbd33 66ba53719a 8e22c48c20 909a9ea5fc 928c9da20c"
echo "{\"scenes\": [\"618310ed87\",\"6855e1ac32\",\"69922a42d8\",\"80ffca8a48\",\"8e6ff28354\"]}" > $R/dev.json
echo "{\"scenes\": [\"4e0b8cbd33\",\"66ba53719a\",\"8e22c48c20\",\"909a9ea5fc\",\"928c9da20c\"]}" > $R/holdout.json
echo "{\"scenes\": [\"618310ed87\",\"6855e1ac32\",\"69922a42d8\",\"80ffca8a48\",\"8e6ff28354\",\"4e0b8cbd33\",\"66ba53719a\",\"8e22c48c20\",\"909a9ea5fc\",\"928c9da20c\"]}" > $R/all.json
$PY $R/baseline_to_json.py $T/spp-t1h/work $T/v5/recall2d/masks $R/base $ALL
$PY tools/mask_recall_2d.py --object-masks $T/v5/recall2d/masks --saga-root $T/spp-t1h/saga_root --work $T/spp-t1h/work --scenes $R/all.json --output $R/parity-work.json | tail -n 1
$PY tools/mask_recall_2d.py --object-masks $T/v5/recall2d/masks --saga-root $T/spp-t1h/saga_root --pred $R/base --scenes $R/all.json --output $R/parity-pred.json | tail -n 1
echo PARITYDONE
mkdir -p $R/masks_all
for s in $ALL; do
  $PY tools/make_gt_object_masks.py --gt $W/outputs/benchmark/gt_saga20 --saga-root $T/spp-t1h/saga_root --scene $s --output $R/masks_all --include-large > $R/masks_all/$s.log 2>&1; echo "$s $?"
done
echo GTDONE

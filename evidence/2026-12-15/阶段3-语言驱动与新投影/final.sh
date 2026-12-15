# stage 3 frozen run: lift project, overlap 0.3, size route, no VLM check; front-end chosen on dev
W=/mnt/data/3dgs-research/project/work/scale; T=$W/outputs/teacher; R=/home/hust/3dgs-research/runtime/ovd2d; S3=/home/hust/3dgs-research/runtime/s3vlm
export HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd $W/saga-restart; PY=$W/env-saga/bin/python
until [ $(find $R/V -name "*.json" | wc -l) -ge 1200 ]; do sleep 120; done
ev() {  # split arm [bootstrap]
  $PY tools/eval_protocol.py --predictions $S3/$1/$2 --gt $W/outputs/benchmark/gt_saga20 --saga-root $T/spp-t1h/saga_root --scenes $R/$1.json --min-mapped 0.85 --skip-strata ${3:+--bootstrap $3} --output $S3/eval-$1-$2.json > $S3/eval-$1-$2.log 2>&1; echo "eval $1 $2 $?"
}
DF="--lift project --saga-root $T/spp-t1h/saga_root --overlap 0.3"
# 1. S + V front-end on dev
$PY tools/detect_first_3d.py $DF --pred $R/S $R/V --scenes $R/all.json --cache $S3/cache-SVp 2>&1 | grep lifted
$PY tools/detect_first_3d.py $DF --pred $R/S $R/V --scenes $R/dev.json --cache $S3/cache-SVp --out $S3/dev/SVp-size --base $T/spp-t1h/b0 --route size > /dev/null 2>&1
ev dev SVp-size
# 2. pick the front-end by dev small mAP (S alone: eval-dev-Sp-size.json)
FE=$(python3 -c "
import json; a=json.load(open(\"$S3/eval-dev-SVp-size.json\"))[\"small\"][\"value\"]; b=json.load(open(\"$S3/eval-dev-Sp-size.json\"))[\"small\"][\"value\"]
print(\"SV\" if a >= b else \"S\")")
echo "front-end chosen on dev: $FE"
if [ $FE = SV ]; then PRED="$R/S $R/V"; C=$S3/cache-SVp; else PRED="$R/S"; C=$S3/cache-Sp; fi
# 3. holdout, once: main + ablations + GT-mask ceiling
$PY tools/detect_first_3d.py $DF --pred $PRED --scenes $R/holdout.json --cache $C --out $S3/holdout/main-size --base $T/spp-t1h/b0 --route size 2>&1 | grep -v "Reading camera" | grep -v "^$"
$PY tools/detect_first_3d.py $DF --pred $PRED --scenes $R/holdout.json --cache $C --out $S3/holdout/main-only > /dev/null 2>&1
$PY tools/detect_first_3d.py $DF --pred $PRED --scenes $R/holdout.json --cache $C --out $S3/holdout/main-class --base $T/spp-t1h/b0 --route class > /dev/null 2>&1
$PY tools/detect_first_3d.py $DF --gt-masks $R/masks_all --scenes $R/holdout.json --cache $S3/cache-GTp --out $S3/holdout/GTp-size --base $T/spp-t1h/b0 --route size > /dev/null 2>&1
$PY tools/detect_first_3d.py $DF --gt-masks $R/masks_all --scenes $R/holdout.json --cache $S3/cache-GTp --out $S3/holdout/GTp-only > /dev/null 2>&1
ev holdout main-size 200
for a in main-only main-class GTp-size GTp-only; do ev holdout $a; done
python3 $S3/show.py /home/hust/3dgs-research/runtime/df3d/eval-holdout-base.json $S3/eval-holdout-main-size.json $S3/eval-holdout-main-only.json $S3/eval-holdout-main-class.json $S3/eval-holdout-GTp-size.json $S3/eval-holdout-GTp-only.json $S3/eval-holdout-GT3D.json
python3 -c "
import json
for f in (\"/home/hust/3dgs-research/runtime/df3d/eval-holdout-base.json\", \"$S3/eval-holdout-main-size.json\"):
  d=json.load(open(f)); print(f.split(\"/\")[-1], \"small boot\", d[\"small\"].get(\"bootstrap\"), \"overall boot\", d[\"overall\"].get(\"bootstrap\"))"
echo FINALDONE

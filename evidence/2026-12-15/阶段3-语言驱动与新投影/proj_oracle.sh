W=/mnt/data/3dgs-research/project/work/scale; T=$W/outputs/teacher; R=/home/hust/3dgs-research/runtime/ovd2d; S3=/home/hust/3dgs-research/runtime/s3vlm
export HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd $W/saga-restart; PY=$W/env-saga/bin/python
$PY tools/detect_first_3d.py --lift project --gt-masks $R/masks_all --saga-root $T/spp-t1h/saga_root --scenes $R/dev.json --cache $S3/cache-GTp --out $S3/dev/GTp-only --overlap 0.3 2>&1 | grep -v "Reading camera"
$PY tools/detect_first_3d.py --lift project --gt-masks $R/masks_all --saga-root $T/spp-t1h/saga_root --scenes $R/dev.json --cache $S3/cache-GTp --out $S3/dev/GTp-route --base $T/spp-t1h/b0 --overlap 0.3 2>&1 | grep -v "Reading camera"
for arm in GTp-only GTp-route; do
  $PY tools/eval_protocol.py --predictions $S3/dev/$arm --gt $W/outputs/benchmark/gt_saga20 --saga-root $T/spp-t1h/saga_root --scenes $R/dev.json --min-mapped 0.85 --skip-strata --output $S3/eval-dev-$arm.json > $S3/eval-dev-$arm.log 2>&1; echo "eval $arm $?"
done
python3 $S3/show.py $S3/eval-dev-GT-only.json $S3/eval-dev-GT-route.json $S3/eval-dev-GTp-only.json $S3/eval-dev-GTp-route.json $S3/eval-dev-GT3D.json
echo PODONE

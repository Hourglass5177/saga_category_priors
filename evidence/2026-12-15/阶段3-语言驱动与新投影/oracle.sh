W=/mnt/data/3dgs-research/project/work/scale; T=$W/outputs/teacher; R=/home/hust/3dgs-research/runtime/ovd2d; S3=/home/hust/3dgs-research/runtime/s3vlm
export HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd $W/saga-restart; PY=$W/env-saga/bin/python
for sp in dev holdout; do
  $PY tools/detect_first_3d.py --gt-masks $R/masks_all --saga-root $T/spp-t1h/saga_root --scenes $R/$sp.json --cache $S3/cache-GT --out $S3/$sp/GT-route --base $T/spp-t1h/b0 --overlap 0.3 2>&1 | grep -v "Reading camera"
  $PY tools/detect_first_3d.py --gt-masks $R/masks_all --saga-root $T/spp-t1h/saga_root --scenes $R/$sp.json --cache $S3/cache-GT --out $S3/$sp/GT-only --overlap 0.3 2>&1 | grep -v "Reading camera"
  for arm in GT-route GT-only; do
    $PY tools/eval_protocol.py --predictions $S3/$sp/$arm --gt $W/outputs/benchmark/gt_saga20 --saga-root $T/spp-t1h/saga_root --scenes $R/$sp.json --min-mapped 0.85 --bootstrap 200 --skip-strata --output $S3/eval-$sp-$arm.json > /dev/null 2>&1; echo "eval $sp $arm $?"
  done
done
echo ORACLEDONE

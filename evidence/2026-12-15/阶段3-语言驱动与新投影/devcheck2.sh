W=/mnt/data/3dgs-research/project/work/scale; T=$W/outputs/teacher; R=/home/hust/3dgs-research/runtime/ovd2d; S3=/home/hust/3dgs-research/runtime/s3vlm
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd $W/saga-restart; PY=$W/env-saga/bin/python
rm -rf $S3/dev/verdict-S-free
/home/hust/3dgs-research/envs/vlm/bin/python tools/vlm_verify.py --mode free --candidates $S3/dev/cand-S --scenes $R/dev.json --out $S3/dev/verdict-S-free 2>&1 | grep -v -i "warn\|Loading"
$PY $S3/cand_truth.py $S3/cache-S $S3/dev/cand-S $W/outputs/benchmark/gt_saga20 $R/dev.json $S3/dev/verdict-S-free
$PY tools/detect_first_3d.py --pred $R/S --saga-root $T/spp-t1h/saga_root --scenes $R/dev.json --cache $S3/cache-S --out $S3/dev/S-route-vlm --base $T/spp-t1h/b0 --overlap 0.3 --verdicts $S3/dev/verdict-S-free 2>&1 | grep verdicts
for arm in S-route S-route-vlm; do
  $PY tools/eval_protocol.py --predictions $S3/dev/$arm --gt $W/outputs/benchmark/gt_saga20 --saga-root $T/spp-t1h/saga_root --scenes $R/dev.json --min-mapped 0.85 --skip-strata --output $S3/eval-dev-$arm.json > /dev/null 2>&1; echo "eval $arm $?"
done
echo DEVCHECK2DONE

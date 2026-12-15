W=/mnt/data/3dgs-research/project/work/scale; T=$W/outputs/teacher; R=/home/hust/3dgs-research/runtime/ovd2d; S3=/home/hust/3dgs-research/runtime/s3vlm
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd $W/saga-restart
$W/env-saga/bin/python tools/detect_first_3d.py --pred $R/S --saga-root $T/spp-t1h/saga_root --scenes $R/dev.json --cache $S3/cache-S --out $S3/dev/S-route --base $T/spp-t1h/b0 --overlap 0.3 --candidates-out $S3/dev/cand-S 2>&1 | grep -v "Reading camera"
for m in free hint; do
  /home/hust/3dgs-research/envs/vlm/bin/python tools/vlm_verify.py --mode $m --candidates $S3/dev/cand-S --scenes $R/dev.json --out $S3/dev/verdict-S-$m 2>&1 | grep -v -i "warn\|Loading"
done
$W/env-saga/bin/python $S3/cand_truth.py $S3/cache-S $S3/dev/cand-S $W/outputs/benchmark/gt_saga20 $R/dev.json $S3/dev/verdict-S-free $S3/dev/verdict-S-hint
echo DEVCHECKDONE

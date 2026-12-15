W=/mnt/data/3dgs-research/project/work/scale; T=$W/outputs/teacher; R=/home/hust/3dgs-research/runtime/ovd2d; S3=/home/hust/3dgs-research/runtime/s3vlm
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd $W/saga-restart; PY=$W/env-saga/bin/python
C="--lift project --pred $R/S --saga-root $T/spp-t1h/saga_root --scenes $R/dev.json --cache $S3/cache-Sp --overlap 0.3"
$PY tools/detect_first_3d.py $C --out $S3/dev/Sp-only 2>&1 | grep -v "Reading camera" | grep -v "^$"
$PY tools/detect_first_3d.py $C --out $S3/dev/Sp-route --base $T/spp-t1h/b0 --candidates-out $S3/dev/cand-Sp 2>&1 | grep instances
/home/hust/3dgs-research/envs/vlm/bin/python tools/vlm_verify.py --candidates $S3/dev/cand-Sp --scenes $R/dev.json --out $S3/dev/verdict-Sp 2>&1 | grep checked
$PY tools/detect_first_3d.py $C --out $S3/dev/Sp-route-vlm --base $T/spp-t1h/b0 --verdicts $S3/dev/verdict-Sp 2>&1 | grep verdicts
$PY $S3/cand_truth.py $S3/cache-Sp $S3/dev/cand-Sp $W/outputs/benchmark/gt_saga20 $R/dev.json $S3/dev/verdict-Sp
for arm in Sp-only Sp-route Sp-route-vlm; do
  $PY tools/eval_protocol.py --predictions $S3/dev/$arm --gt $W/outputs/benchmark/gt_saga20 --saga-root $T/spp-t1h/saga_root --scenes $R/dev.json --min-mapped 0.85 --skip-strata --output $S3/eval-dev-$arm.json > $S3/eval-dev-$arm.log 2>&1; echo "eval $arm $?"
done
python3 $S3/show.py /home/hust/3dgs-research/runtime/df3d/eval-dev-base.json $S3/eval-dev-S-route.json $S3/eval-dev-S-route-vlm.json $S3/eval-dev-Sp-only.json $S3/eval-dev-Sp-route.json $S3/eval-dev-Sp-route-vlm.json
echo SPDONE

W=/mnt/data/3dgs-research/project/work/scale; T=$W/outputs/teacher; R=/home/hust/3dgs-research/runtime/ovd2d; S3=/home/hust/3dgs-research/runtime/s3vlm
cd $W/saga-restart; PY=$W/env-saga/bin/python
for sp in dev holdout; do
  $PY $S3/oracle3d.py $S3/cache-GT $W/outputs/benchmark/gt_saga20 $R/$sp.json $S3/$sp/GT3D
  $PY tools/eval_protocol.py --predictions $S3/$sp/GT3D --gt $W/outputs/benchmark/gt_saga20 --saga-root $T/spp-t1h/saga_root --scenes $R/$sp.json --min-mapped 0.85 --skip-strata --output $S3/eval-$sp-GT3D.json > $S3/eval-$sp-GT3D.log 2>&1; echo "eval $sp GT3D $?"
done
echo O3DONE

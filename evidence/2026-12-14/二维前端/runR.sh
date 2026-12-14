W=/mnt/data/3dgs-research/project/work/scale; T=$W/outputs/teacher; R=/home/hust/3dgs-research/runtime/ovd2d
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd $W/saga-restart
for split in dev holdout; do
  /home/hust/3dgs-research/envs/vlm/bin/python tools/open_vocab_2d.py --method rex --tile 0 --need-mib 9000 --out $R/R --scenes $R/$split.json >> $R/logs/R.log 2>&1; echo "R $split run $?"
  $W/env-saga/bin/python tools/mask_recall_2d.py --object-masks $R/masks_all --saga-root $T/spp-t1h/saga_root --pred $R/R --scenes $R/$split.json --output $R/eval/R-$split.json > $R/logs/R-$split-eval.log 2>&1; echo "R $split eval $?"
done

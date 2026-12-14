W=/mnt/data/3dgs-research/project/work/scale; T=$W/outputs/teacher; R=/home/hust/3dgs-research/runtime/ovd2d
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=$W/saga/third_party/GroundingDINO
cd $W/saga-restart
$W/env-saga/bin/python tools/open_vocab_2d.py --method gdino --score-threshold 0.25 --need-mib 4300 --out $R/G --scenes $R/all.json > $R/logs/G.log 2>&1; echo "G run $?"
$W/env-saga/bin/python tools/mask_recall_2d.py --object-masks $R/masks_all --saga-root $T/spp-t1h/saga_root --pred $R/G --scenes $R/dev.json --output $R/eval/G-dev.json > $R/logs/G-eval.log 2>&1; echo "G eval $?"

set -u; W=/mnt/data/3dgs-research/project/work/scale; O=$W/outputs; T=$O/teacher; S8=/home/hust/3dgs-research/runtime/s8val50; PY=$W/env-saga/bin/python; export HF_HUB_OFFLINE=1; cd $W/saga-restart
G="--gt $O/benchmark/gt_saga20_val50 --saga-root $T/spp-v50/saga_root --scenes $S8/val50.json --min-mapped 0.80"
C=""; for n in g-shuffle0 g-shuffle1 g-shuffle2 g-agnostic g-quantile g-component g-oldprior; do C="$C --control $n=$S8/R/$n"; done
$PY tools/paired_bootstrap.py --method $S8/R/g --base $S8/B $C $G --rounds 500 --output $S8/paired-g.json > $S8/paired-g.log 2>&1
echo "paired $?"
echo REFINEDONE

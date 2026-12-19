#!/bin/bash
W=/mnt/data/3dgs-research/project/work/scale; R=/home/hust/3dgs-research/runtime/s10mem
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
cd $W/saga-restart
$W/env-saga/bin/python tools/frame_coverage.py --gt $W/outputs/v50xfer/gt_saga20_val50 --mirror $W/outputs/scannetpp/mirror/anno/scannet++/data --prepared $W/outputs/benchmark/prepared_val50/scenes --buckets $R/lb-val50.json --scenes $W/outputs/v50xfer/val50.json --output $R/cov/cov-val50.json --jobs 12 > $R/cov/cov-val50.log 2>&1
echo DONE $? >> $R/cov/cov-val50.log

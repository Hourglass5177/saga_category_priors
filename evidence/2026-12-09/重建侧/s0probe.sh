#!/bin/bash
set -u
W=/mnt/data/3dgs-research/project/work/scale; R=/home/hust/3dgs-research/runtime/teacher; T=$W/outputs/teacher; V=$T/v5
cd $W/saga-restart; PY=../env-saga/bin/python
GT=$W/outputs/benchmark/gt_saga20; ROOT=$T/spp-t1h/saga_root; SC=$R/refin/spp-dev.json
$PY tools/recon_small_probe.py --gt $GT --saga-root $ROOT --scenes $SC --sh-degree 3 --label r0 --output $V/probe/r0-dev.json > $V/probe/r0-dev.log 2>&1; echo "r0 $?"
$PY tools/recon_small_probe.py --gt $GT --saga-root $ROOT --scenes $SC --sh-degree 3 --only 8e6ff28354 --models $W/outputs/scannetpp/models --label 8e6-uncapped --output $V/probe/8e6-uncapped.json > $V/probe/8e6-uncapped.log 2>&1; echo "unc $?"
echo S0DONE

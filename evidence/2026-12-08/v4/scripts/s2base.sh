#!/bin/bash
set -u
W=/mnt/data/3dgs-research/project/work/scale; R=/home/hust/3dgs-research/runtime/teacher; T=$W/outputs/teacher
cd $W/saga-restart; PY=../env-saga/bin/python; H=$W/outputs/teacher/v4/holdout
declare -A GT=([sn]=$W/outputs/gt [spp]=$W/outputs/benchmark/gt_saga20)
declare -A ROOT=([sn]=$R/sn-t1/saga_root [spp]=$T/spp-t1h/saga_root)
declare -A RUN=([sn]=$R/sn-t1/b0 [spp]=$T/spp-t1h/b0)
declare -A MM=([sn]=0.9 [spp]=0.85)
for ds in sn spp; do
  SC=$H/$ds-holdout.json
  ( $PY tools/eval_protocol.py --predictions ${RUN[$ds]} --gt ${GT[$ds]} --saga-root ${ROOT[$ds]} --scenes $SC --min-mapped ${MM[$ds]} --bootstrap 200 --output $H/$ds/eval_base.json > $H/$ds/eval_base.log 2>&1 ) &
  ( $PY tools/refinalize.py --run ${RUN[$ds]} --saga-root ${ROOT[$ds]} --scenes $SC --output-root $H/$ds/fix --merge-synonyms --low-threshold 0.2 > $H/$ds/fix.log 2>&1 && \
    $PY tools/eval_protocol.py --predictions $H/$ds/fix --gt ${GT[$ds]} --saga-root ${ROOT[$ds]} --scenes $SC --min-mapped ${MM[$ds]} --bootstrap 200 --output $H/$ds/eval_fix.json > $H/$ds/eval_fix.log 2>&1 ) &
done; wait; echo BASEDONE

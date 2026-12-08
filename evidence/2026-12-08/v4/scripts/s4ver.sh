#!/bin/bash
set -u
W=/mnt/data/3dgs-research/project/work/scale; R=/home/hust/3dgs-research/runtime/teacher; T=$W/outputs/teacher
cd $W/saga-restart; PY=../env-saga/bin/python; S1=$R/step1; V=$W/outputs/teacher/v4
declare -A GT=([sn]=$W/outputs/gt [spp]=$W/outputs/benchmark/gt_saga20)
declare -A ROOT=([sn]=$R/sn-t1/saga_root [spp]=$T/spp-t1h/saga_root)
declare -A SC=([sn]=$R/refin/sn-dev.json [spp]=$R/refin/spp-dev.json)
declare -A MM=([sn]=0.9 [spp]=0.85)
for ds in sn spp; do
  ( $PY tools/clip_verify.py --predictions $V/dev-cstar/$ds --clip $V/clip/$ds-cstar.json --scenes ${SC[$ds]} --output-root $V/dev-cstar-clip/$ds > $V/dev-cstar-clip-$ds.log 2>&1 && \
    $PY tools/eval_protocol.py --predictions $V/dev-cstar-clip/$ds --gt ${GT[$ds]} --saga-root ${ROOT[$ds]} --scenes ${SC[$ds]} --min-mapped ${MM[$ds]} --bootstrap 200 --output $S1/$ds/eval_cstar-clip.json > $S1/$ds/eval_cstar-clip.log 2>&1 ) &
done; wait; echo VERDONE

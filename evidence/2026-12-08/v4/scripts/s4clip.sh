#!/bin/bash
set -u
W=/mnt/data/3dgs-research/project/work/scale; R=/home/hust/3dgs-research/runtime/teacher; T=$W/outputs/teacher
cd $W/saga-restart; PY=../env-saga/bin/python; S1=$R/step1; V=$W/outputs/teacher/v4
declare -A ROOT=([sn]=$R/sn-t1/saga_root [spp]=$T/spp-t1h/saga_root)
declare -A SC=([sn]=$R/refin/sn-dev.json [spp]=$R/refin/spp-dev.json)
for ds in spp sn; do
  $PY tools/merge_candidates.py --predictions $S1/$ds/fix --saga-root ${ROOT[$ds]} --scenes ${SC[$ds]} --output-root $V/dev-cstar/$ds --candidates $S1/$ds/cand-prior --gate prior --take host --score s3 --rank append > $V/dev-cstar/$ds.log 2>&1 || mkdir -p $V/dev-cstar
  env HF_HUB_OFFLINE=1 PYTHONPATH=$W/saga/third_party/GroundingDINO $PY tools/clip_name.py --mode candidate --predictions $V/dev-cstar/$ds --scenes ${SC[$ds]} --saga-root ${ROOT[$ds]} --max-score 0.3 --min-support 10 --other-class --output $V/clip/$ds-cstar.json > $V/clip/$ds-cstar.log 2>&1
  echo "$ds clip done"
done
echo CLIPDONE

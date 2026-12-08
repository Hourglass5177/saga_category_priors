#!/bin/bash
# Plan v4 step 1 grid (rerun after disk-full): arm outputs on tmpfs, deleted after eval
set -u
W=/mnt/data/3dgs-research/project/work/scale; R=/home/hust/3dgs-research/runtime/teacher; T=$W/outputs/teacher
cd $W/saga-restart; PY=../env-saga/bin/python; S1=$R/step1; TMPW=/tmp/step1w
declare -A GT=([sn]=$W/outputs/gt [spp]=$W/outputs/benchmark/gt_saga20)
declare -A ROOT=([sn]=$R/sn-t1/saga_root [spp]=$T/spp-t1h/saga_root)
declare -A SC=([sn]=$R/refin/sn-dev.json [spp]=$R/refin/spp-dev.json)
declare -A MM=([sn]=0.9 [spp]=0.85)
evalit() { ds=$1; pred=$2; out=$3; $PY tools/eval_protocol.py --predictions $pred --gt ${GT[$ds]} --saga-root ${ROOT[$ds]} --scenes ${SC[$ds]} --min-mapped ${MM[$ds]} --bootstrap 200 --output $out > $out.log 2>&1; }
cleanup() { case "$1" in /tmp/step1w/*) rm -rf -- "$1";; *) echo "refuse cleanup $1";; esac; }
arm() { ds=$1; n=$2; shift 2
  $PY tools/merge_candidates.py --predictions $S1/$ds/fix --saga-root ${ROOT[$ds]} --scenes ${SC[$ds]} --output-root $TMPW/$ds/$n "$@" > $S1/$ds/$n.log 2>&1 \
   && cp $TMPW/$ds/$n/merge_summary.json $S1/$ds/merge_$n.json && evalit $ds $TMPW/$ds/$n $S1/$ds/eval_$n.json
  cleanup $TMPW/$ds/$n; }
mkdir -p $TMPW
for ds in sn spp; do
  evalit $ds $S1/$ds/base $S1/$ds/eval_base.json &
  evalit $ds $S1/$ds/fix $S1/$ds/eval_fix.json &
  for take in background host; do for sc in s1 s2 s3; do for rank in append mixed; do
    arm $ds grid-$take-$sc-$rank --candidates $S1/$ds/cand-prior --gate prior --take $take --score $sc --rank $rank &
  done; done; wait; done
  echo "$ds grid done"
done
echo GRIDDONE

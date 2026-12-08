#!/bin/bash
# Plan v4 step 1: offline candidate merge on dev (CPU only)
set -u
W=/mnt/data/3dgs-research/project/work/scale; R=/home/hust/3dgs-research/runtime/teacher; T=$W/outputs/teacher
cd $W/saga-restart; PY=../env-saga/bin/python; S1=$R/step1; mkdir -p $S1
V2=configs/baseline/metric-priors-train-v2.json
declare -A GT=([sn]=$W/outputs/gt [spp]=$W/outputs/benchmark/gt_saga20)
declare -A ROOT=([sn]=$R/sn-t1/saga_root [spp]=$T/spp-t1h/saga_root)
declare -A RUN=([sn]=$R/sn-t1/b0 [spp]=$T/spp-t1h/b0)
declare -A SC=([sn]=$R/refin/sn-dev.json [spp]=$R/refin/spp-dev.json)
declare -A MM=([sn]=0.9 [spp]=0.85)
evalit() { ds=$1; pred=$2; out=$3; $PY tools/eval_protocol.py --predictions $pred --gt ${GT[$ds]} --saga-root ${ROOT[$ds]} --scenes ${SC[$ds]} --min-mapped ${MM[$ds]} --bootstrap 200 --output $out > $out.log 2>&1; }
for ds in sn spp; do
  # export fix (synonyms + 0.2)
  $PY tools/refinalize.py --run ${RUN[$ds]} --saga-root ${ROOT[$ds]} --scenes ${SC[$ds]} --output-root $S1/$ds/fix --merge-synonyms --low-threshold 0.2 > $S1/$ds/fix.log 2>&1 || mkdir -p $S1/$ds
  $PY tools/refinalize.py --run ${RUN[$ds]} --saga-root ${ROOT[$ds]} --scenes ${SC[$ds]} --output-root $S1/$ds/fix --merge-synonyms --low-threshold 0.2 > $S1/$ds/fix.log 2>&1
  ln -sfn ${RUN[$ds]} $S1/$ds/base
  # candidate files per gate condition (channel fixed by the true v2 prior)
  for g in prior agnostic shuffle0 shuffle1 shuffle2; do
    case $g in prior) a="--prior-mode prior";; agnostic) a="--prior-mode agnostic";; shuffle*) a="--prior-mode shuffle --prior-seed ${g#shuffle}";; esac
    $PY tools/gvote_components.py --votes $R/funnel/gvote/$ds --gt ${GT[$ds]} --saga-root ${ROOT[$ds]} --scenes ${SC[$ds]} --prior-path $V2 --tau 3 $a --write-candidates $S1/$ds/cand-$g --output $S1/$ds/cand-$g.json > $S1/$ds/cand-$g.log 2>&1 &
  done; wait
  echo "$ds candidates done"
done
# grid on the prior gate
for ds in sn spp; do
  for take in background host; do for sc in s1 s2 s3; do for rank in append mixed; do
    n=grid-$take-$sc-$rank
    ( $PY tools/merge_candidates.py --predictions $S1/$ds/fix --candidates $S1/$ds/cand-prior --saga-root ${ROOT[$ds]} --scenes ${SC[$ds]} --output-root $S1/$ds/$n --gate prior --take $take --score $sc --rank $rank > $S1/$ds/$n.log 2>&1 && evalit $ds $S1/$ds/$n $S1/$ds/eval_$n.json ) &
  done; done; wait; done
  evalit $ds $S1/$ds/base $S1/$ds/eval_base.json &
  evalit $ds $S1/$ds/fix $S1/$ds/eval_fix.json &
  wait
  echo "$ds grid done"
done
echo GRIDDONE

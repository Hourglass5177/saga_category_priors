#!/bin/bash
set -u
W=/mnt/data/3dgs-research/project/work/scale; R=/home/hust/3dgs-research/runtime/teacher; T=$W/outputs/teacher
cd $W/saga-restart; PY=../env-saga/bin/python; V=$W/outputs/teacher/v4; S3=$V/s3; mkdir -p $S3
V2=configs/baseline/metric-priors-train-v2.json
GT=$W/outputs/benchmark/gt_saga20; ROOT=$T/spp-t1h/saga_root; SC=$R/refin/spp-dev.json; S1=$R/step1
until grep -q ZOOMDONE $V/s3zoom.log; do sleep 30; done
for c in prior off shuffle; do
  env HF_HUB_OFFLINE=1 PYTHONPATH=$W/saga/third_party/GroundingDINO $PY tools/mask_lift_probe.py --gt $GT --saga-root $ROOT --work $T/spp-t1h/work --scenes $SC --sh-degree 3 \
    --extra-masks $V/zoom --extra-size-check $c --extra-prior-path $V2 --extra-prior-seed 0 --save-votes $S3/votes-$c --output $S3/probe-$c.json > $S3/probe-$c.log 2>&1
  echo "probe $c done"
done
for c in prior off shuffle; do
  ( $PY tools/gvote_components.py --votes $S3/votes-$c --gt $GT --saga-root $ROOT --scenes $SC --prior-path $V2 --tau 3 --prior-mode prior --write-candidates $S3/cand-$c --output $S3/cand-$c.json > $S3/cand-$c.log 2>&1 && \
    $PY tools/merge_candidates.py --predictions $S1/spp/fix --saga-root $ROOT --scenes $SC --output-root $S3/merged-$c --candidates $S3/cand-$c --gate prior --take host --score s3 --rank append > $S3/merged-$c.log 2>&1 && \
    $PY tools/eval_protocol.py --predictions $S3/merged-$c --gt $GT --saga-root $ROOT --scenes $SC --min-mapped 0.85 --bootstrap 200 --output $S1/spp/eval_zoom-$c.json > $S1/spp/eval_zoom-$c.log 2>&1 ) &
done; wait
echo S3DONE

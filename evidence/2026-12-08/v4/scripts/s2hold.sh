#!/bin/bash
set -u
W=/mnt/data/3dgs-research/project/work/scale; R=/home/hust/3dgs-research/runtime/teacher; T=$W/outputs/teacher
cd $W/saga-restart; PY=$W/env-saga/bin/python; V=$W/outputs/teacher/v4; H=$V/holdout; mkdir -p $H
WT=/home/hust/3dgs-research/cloud-root/autodl-tmp/saga/workspace/saga/weights
echo '{"scenes": ["4e0b8cbd33", "66ba53719a", "8e22c48c20", "909a9ea5fc", "928c9da20c"]}' > $H/spp-holdout.json
cp $R/refin/sn-holdout.json $H/sn-holdout.json
P="--postprocess-arg"
G="--disable-other-classes $P --merge-synonyms $P --export-low-threshold $P 0.2 $P --gvote-take $P host $P --gvote-score $P s3 $P --gvote-rank $P append $P --gvote-candidates"
common="--python $PY --weights $WT --pythonpath $W/saga/third_party/GroundingDINO --postprocess-need-mib 8000"
arms=(--arm cstar-prior " $G $P prior" --arm cstar-agnostic " $G $P agnostic" --arm cstar-shuffle0 " $G $P shuffle $P --gvote-seed $P 0" --arm cstar-ungated " $G $P none")
$PY tools/make_teacher_jobs.py --scenes $H/sn-holdout.json --saga-root /mnt/data/3dgs-research/project/cloud-root/autodl-tmp/saga/data/scannet-saga \
  --work-from $R/sn-t1 --run v4h-sn --sh-degree 0 "${arms[@]}" --out-root $H/sn --jobs $H/sn/jobs.jsonl $common | tail -1
$PY tools/make_teacher_jobs.py --scenes $H/spp-holdout.json --saga-root $W/outputs/benchmark/scenes_half \
  --work-from $T/spp-t1h --run v4h-spp --sh-degree 3 "${arms[@]}" --out-root $H/spp --jobs $H/spp/jobs.jsonl $common | tail -1
cat $H/spp/jobs.jsonl $H/sn/jobs.jsonl > $H/jobs.jsonl
until grep -q "probe shuffle done" $V/s3probe.log; do sleep 60; done
$PY tools/gpu_queue.py --jobs $H/jobs.jsonl --status $H/status.json --need 8000 --workers 1 --settle 30 --retries 1 --poll 20 --log-dir $H/logs > $H/queue.log 2>&1
echo HOLDQDONE

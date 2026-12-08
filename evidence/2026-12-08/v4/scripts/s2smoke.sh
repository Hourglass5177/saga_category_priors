#!/bin/bash
set -u
W=/mnt/data/3dgs-research/project/work/scale; R=/home/hust/3dgs-research/runtime/teacher
cd $W/saga-restart; PY=$W/env-saga/bin/python; O=$W/outputs/teacher/v4/smoke
mkdir -p $O
echo '{"scenes": ["scene0063_00", "scene0100_00", "scene0169_00"]}' > $O/in.json
P="--postprocess-arg"
CSTAR="--disable-other-classes $P --merge-synonyms $P --export-low-threshold $P 0.2 $P --gvote-candidates $P prior $P --gvote-take $P host $P --gvote-score $P s3 $P --gvote-rank $P append"
$PY tools/make_teacher_jobs.py --scenes $O/in.json --saga-root /mnt/data/3dgs-research/project/cloud-root/autodl-tmp/saga/data/scannet-saga \
  --work-from $R/sn-t1 --run v4s --sh-degree 0 --arm off " --disable-other-classes" --arm cstar " $CSTAR" \
  --out-root $O --jobs $O/jobs.jsonl --python $PY --weights /home/hust/3dgs-research/cloud-root/autodl-tmp/saga/workspace/saga/weights \
  --pythonpath $W/saga/third_party/GroundingDINO --postprocess-need-mib 8000 | tail -1
$PY tools/gpu_queue.py --jobs $O/jobs.jsonl --status $O/status.json --need 8000 --workers 1 --settle 30 --retries 0 --poll 20 --log-dir $O/logs > $O/queue.log 2>&1
echo QDONE

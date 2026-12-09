#!/bin/bash
set -u
W=/mnt/data/3dgs-research/project/work/scale; R=/home/hust/3dgs-research/runtime/teacher; T=$W/outputs/teacher; V=$T/v5
SC=$R/refin/spp-dev.json; SCENES=$(python3 -c "import json;print(\" \".join(json.load(open(\"$SC\"))[\"scenes\"]))")
for arm in r1a r2; do
  bash $V/v5down.sh $arm $SC "$V/recon/$arm/SID/point_cloud/iteration_30000/scene_point_cloud.ply"
done
echo S3DOWNDONE
# random control only if targeted densification beats standard densification on dev small-object mAP
go=$(python3 -c "import json;a=json.load(open(\"$V/down/r1a/eval_cstar.json\"))[\"small\"][\"value\"];b=json.load(open(\"$V/down/r2/eval_cstar.json\"))[\"small\"][\"value\"];print(int(b>a))")
echo "r2 beats r1a: $go"
if [ "$go" = 1 ]; then
  for s in $SCENES; do bash $V/v5train.sh r2rand $s -r 2 --focus-mode random --focus-seed 0 --focus-masks $V/focus/prior/$s.npz; done
  bash $V/v5down.sh r2rand $SC "$V/recon/r2rand/SID/point_cloud/iteration_30000/scene_point_cloud.ply"
fi
echo S3DONE

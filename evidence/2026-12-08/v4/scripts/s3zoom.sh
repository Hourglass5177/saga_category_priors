#!/bin/bash
set -u
W=/mnt/data/3dgs-research/project/work/scale; R=/home/hust/3dgs-research/runtime/teacher; T=$W/outputs/teacher
cd $W/saga-restart; PY=../env-saga/bin/python; V=$W/outputs/teacher/v4; WT=/home/hust/3dgs-research/cloud-root/autodl-tmp/saga/workspace/saga/weights
for s in $(python3 -c "import json;print(' '.join(json.load(open('$R/refin/spp-dev.json'))['scenes']))"); do
  env HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=$W/saga/third_party/GroundingDINO $PY tools/zoom_detect.py \
    --images $T/spp-t1h/saga_root/$s/fastRecon/dense/sparse/0/images --out $V/zoom/$s \
    --sam-checkpoint $WT/sam_vit_h_4b8939.pth --dino-checkpoint $WT/groundingdino_swint_ogc.pth --dino-config $WT/GroundingDINO_SwinT_OGC.py > $V/zoom/$s.log 2>&1
  echo "$s $(tail -n 1 $V/zoom/$s.log)"
done
echo ZOOMDONE

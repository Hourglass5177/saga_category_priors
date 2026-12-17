#!/bin/bash
# 新 ScanNet++ 场景（tr45）：等下载 -> 拼官方目录 -> 原始词表真值 -> 场景准备（与 val50 同参：120 帧、20 万点；图片来自 zipnerf 镜像原分辨率 jpg）
set -u
W=/mnt/data/3dgs-research/project/work/scale; O=$W/outputs; M=$O/scannetpp/mirror
RAW=$O/scannetpp/raw_tr; RR=$O/scannetpp/zn_rendered; PREP=$O/benchmark/prepared_tr; GR=$O/benchmark/gt_raw_tr
PY=$W/env-saga/bin/python; L=$O/benchmark/logs_tr
mkdir -p $L $GR; cd $W/saga-restart
left=$(cat $M/zn/tr45.txt)
while [ -n "$left" ]; do
  next=""
  for sid in $left; do
    if [ ! -f $M/zn/$sid.done ]; then
      grep -q DLDONE $M/zn/dl.out 2>/dev/null && { echo "prep $sid no-download"; continue; }
      next="$next $sid"; continue; fi
    $PY tools/scannetpp_mirror_root.py --anno $M/anno/scannet++ --iphone $M/anno/scannet++ --out $RAW --sid $sid > /dev/null
    [ -f $GR/$sid.npz ] || $PY tools/scannetpp_gt.py --sid $sid --raw-root $RAW --vocab raw --output $GR > $L/gt-$sid.log 2>&1
    echo "gt $sid $?"
    [ -f $PREP/scenes/$sid/scannetpp_prep_report.json ] || $PY tools/scannetpp_scene_prep.py --sid $sid --raw-root $RAW --output $PREP \
      --rendered-root $RR --image-source rendered --max-frames 120 --points 200000 > $L/prep-$sid.log 2>&1
    echo "prep $sid $?"
  done
  left=$next
  [ -n "$left" ] && sleep 60
done
echo PREPDONE

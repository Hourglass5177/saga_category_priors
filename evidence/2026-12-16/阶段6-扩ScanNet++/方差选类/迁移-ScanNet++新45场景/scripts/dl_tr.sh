#!/bin/bash
# 下载新 ScanNet++ 场景：标注镜像取 网格 + 实例标注 + 官方 iPhone 位姿；zipnerf 镜像取帧号最前的 120 张原分辨率 jpg（一次范围请求）。
# 用法：bash dl_tr.sh <场景清单> <并行路数>
set -u
M=/mnt/data/3dgs-research/project/work/scale/outputs/scannetpp/mirror; RR=/mnt/data/3dgs-research/project/work/scale/outputs/scannetpp/zn_rendered
ANNO=https://hf-mirror.com/datasets/ziwang1105/yuxi-scannetpp/resolve/main/scannet_plus_plus.zip
ZN=https://hf-mirror.com/datasets/haotongl/scannetpp_zipnerf/resolve/main
mkdir -p $M/zn/lists $RR
one() {
  sid=$1
  if [ -f $M/zn/$sid.done ]; then echo "$sid 已有"; return; fi
  grep -P "^scannet\+\+/data/$sid/(iphone/pose_intrinsic_imu.json|scans/mesh_aligned_0.05_semantic.ply|scans/segments_anno.json)\t" $M/list-anno.tsv > $M/zn/lists/anno-$sid.tsv
  for t in 1 2 3; do python3 /tmp/rfetch.py $ANNO $M/anno $M/zn/lists/anno-$sid.tsv > $M/zn/lists/anno-$sid.log 2>&1 && break; sleep 30; done || { echo "$sid anno 失败"; return; }
  for t in 1 2 3; do [ -s $M/zn/lists/zip-$sid.tsv ] || timeout 900 python3 /tmp/rlist.py $ZN/$sid.zip $M/zn/lists/zip-$sid.tsv > /dev/null 2>&1; [ -s $M/zn/lists/zip-$sid.tsv ] && break; sleep 30; done
  [ -s $M/zn/lists/zip-$sid.tsv ] || { echo "$sid 清单失败"; return; }
  python3 $M/zn/zn_fetch.py $ZN/$sid.zip $M/zn/lists/zip-$sid.tsv $sid $M/zn 120 > $M/zn/lists/zip-$sid.log 2>&1 || { echo "$sid 图片失败"; return; }
  mkdir -p $RR/$sid/rgb
  for f in $M/zn/$sid/images/iphone/*.jpg; do ln -sfn $f $RR/$sid/rgb/$(basename $f); done
  touch $M/zn/$sid.done; echo "$sid ok $(ls $RR/$sid/rgb | wc -l) 帧"
}
for sid in $(cat $1); do
  while [ $(jobs -r | wc -l) -ge $2 ]; do sleep 5; done
  one $sid &
done
wait
echo DLDONE

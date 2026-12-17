#!/bin/bash
# 重建 ScanNet++ 先验，剔除新测试场景：官方 train 838 个（已去掉旧 20 个和 val）再去掉 tr45 → 下 segments_anno.json → 建 scannetpp-train-ex45.json
set -u
W=/mnt/data/3dgs-research/project/work/scale; M=$W/outputs/scannetpp/mirror; PY=$W/env-saga/bin/python
U=https://hf-mirror.com/datasets/ziwang1105/yuxi-scannetpp/resolve/main/scannet_plus_plus.zip
D=$M/anno-train2; mkdir -p $D
cat $M/anno-train/part-0* | awk -F'\t' 'NR==FNR{x[$1]=1; next} {split($1,a,"/"); if (!(a[3] in x)) print}' $M/zn/tr45.txt - > $D/want.tsv
echo "待下 $(wc -l < $D/want.tsv)（838 去掉 tr45 中的 $(cat $M/anno-train/part-0* | cut -d/ -f3 | grep -cFf $M/zn/tr45.txt) 个）"
split -n l/4 -d $D/want.tsv $D/part-
for p in $D/part-0*; do python3 /tmp/rfetch.py $U $D $p > $p.log 2>&1 < /dev/null & done
wait
echo "已下 $(ls $D/scannet++/data/*/scans/segments_anno.json | wc -l)"
cd $W/saga-restart
$PY tools/scannetpp_priors.py --raw-root $D/scannet++ --output configs/priors/scannetpp-train-ex45.json --report $D/report.json > $D/build.log 2>&1
echo "build $?"
echo PRIORDONE

#!/bin/bash
# 老师管线某场景 b1、b0 都出结果后，把它的掩码目录（每场景约 1.5 GB，压缩比约 800 倍）打包成 masks.tar.zst 再删原目录，防磁盘写满。到 POSTDONE 为止。
set -u
O=/mnt/data/3dgs-research/project/work/scale/outputs; T=$O/teacher/spp-tr; L=$O/benchmark/logs_tr
while true; do
  for w in $T/work/*/; do
    sid=$(basename $w)
    [ -d $w/masks ] && [ -f $T/b1/$sid/output.json ] && [ -f $T/b0/$sid/output.json ] || continue
    tar -C $w -cf - masks | zstd -1 -T4 -q -o $w/masks.tar.zst && zstd -t -q $w/masks.tar.zst && rm -rf $w/masks && echo "$(date +%H:%M) $sid 掩码已打包"
  done
  grep -q POSTDONE $L/post.out 2>/dev/null && break
  sleep 300
done
echo CLEANDONE

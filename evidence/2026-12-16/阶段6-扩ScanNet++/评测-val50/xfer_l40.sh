#!/bin/bash
# 分块经本机中转 cloud1 -> l40，每块失败重试 3 次；每块传完打一行日志，方便看进度
X=/mnt/data/3dgs-research/project/work/scale/outputs/v50xfer
piece() {  # $1 名称  $2 cloud1 上的父目录  $3 子目录
  for t in 1 2 3; do
    ssh -o ConnectTimeout=20 -o ServerAliveInterval=30 cloud1 "tar -C $2 -cf - $3 | zstd -1 -T1 -c" | ssh -o ConnectTimeout=20 -o ServerAliveInterval=30 l40 "zstd -d -c | tar -C $X -xf -"
    rc=("${PIPESTATUS[@]}"); [ "${rc[0]}" = 0 ] && [ "${rc[1]}" = 0 ] && { echo "$(date +%H:%M) $1 ok"; return 0; }
    echo "$(date +%H:%M) $1 fail try $t rc ${rc[*]}"
  done
  return 1
}
S8=/home/hust/3dgs-research/runtime/s8val50
piece gt /mnt/data/3dgs-research/project/work/scale/outputs/benchmark gt_saga20_val50 || exit 1
for a in g g-shuffle0 g-shuffle1 g-shuffle2 g-agnostic g-quantile g-component g-oldprior; do piece $a $S8 R/$a || exit 1; done
echo XFERDONE

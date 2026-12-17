#!/bin/bash
# 盯基线 B 合并 + 修边 + 配对：VARDONE / 修边脚本没了 / 45 分钟没有任何文件更新 / 超时
O=/mnt/data/3dgs-research/project/work/scale/outputs; L=$O/benchmark/logs_tr; S9=/home/hust/3dgs-research/runtime/s9tr
MAXMIN=$1; start=$(date +%s)
while true; do
  s=$(ssh -o ConnectTimeout=20 l40 "grep -q VARDONE $S9/var.out && echo done; kill -0 2203868 2>/dev/null || echo gone; [ \$(find $L $S9 -maxdepth 4 -newermt '-45 minutes' 2>/dev/null | wc -l) -eq 0 ] && echo stall" 2>/dev/null)
  case "$s" in *done*) echo DONE; break;; *gone*) echo GONE; break;; *stall*) echo STALL; break;; esac
  [ $(( ($(date +%s) - start) / 60 )) -ge $MAXMIN ] && { echo TIMEOUT; break; }
  sleep 120
done
ssh l40 "date; tail -n 2 $L/sam3.out $L/post.out; tail -n 3 $L/merge.log | cut -c1-200; cat $S9/var.out"

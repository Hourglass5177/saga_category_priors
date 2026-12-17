#!/bin/bash
# 盯 l40 上新场景流水线：POSTDONE / 磁盘剩余 < 8G / 流水线脚本全没了 / 所有日志 30 分钟没动 / 超过 $1 分钟，任一发生就返回
O=/mnt/data/3dgs-research/project/work/scale/outputs; L=$O/benchmark/logs_tr; M=$O/scannetpp/mirror
MAXMIN=$1; start=$(date +%s)
while true; do
  s=$(ssh -o ConnectTimeout=20 l40 "grep -q POSTDONE $L/post.out && echo done; [ \$(df --output=avail -BG /mnt/data | tail -n 1 | tr -dc 0-9) -lt 8 ] && echo disk; kill -0 2080516 2>/dev/null || echo gone; [ \$(find $L $M/zn $O/teacher/spp-tr/logs /home/hust/3dgs-research/runtime/s9tr -maxdepth 2 -newermt '-30 minutes' 2>/dev/null | wc -l) -eq 0 ] && echo stall" 2>/dev/null)
  case "$s" in *done*) echo DONE; break;; *disk*) echo DISK; break;; *gone*) echo GONE; break;; *stall*) echo STALL; break;; esac
  [ $(( ($(date +%s) - start) / 60 )) -ge $MAXMIN ] && { echo TIMEOUT; break; }
  sleep 120
done
ssh l40 "date; df -h /mnt/data | tail -n 1; tail -n 3 $M/zn/dl.out; tail -n 2 $M/zn/dlprior.out; echo prep \$(grep -c '^prep .* 0\$' $L/prep.out) / \$(grep -c '^prep' $L/prep.out); tail -n 2 $L/train-a.out $L/train-b.out $L/sam3.out $L/post.out $L/clean.out 2>/dev/null; tail -n 1 $L/sam3.log 2>/dev/null | cut -c1-120; grep -c 'exit 0' $O/teacher/spp-tr/queue.log 2>/dev/null; grep 'exit [1-9]' $O/teacher/spp-tr/queue.log 2>/dev/null | tail -n 3"

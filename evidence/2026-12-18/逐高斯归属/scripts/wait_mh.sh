#!/bin/bash
# 盯空间测量：MHDONE / 进程没了 / 日志 20 分钟不动 / 超时
D=/home/hust/3dgs-research/runtime/s10mem; MAXMIN=$1; start=$(date +%s)
while true; do
  s=$(ssh -o ConnectTimeout=20 l40 "grep -q MHDONE $D/mh.out && echo done; pgrep -f memhead.sh >/dev/null || echo gone; [ \$(find $D/mh-val50.log -newermt '-20 minutes' | wc -l) -eq 0 ] && echo stall" 2>/dev/null)
  case "$s" in *done*) echo DONE; break;; *gone*) echo GONE; break;; *stall*) echo STALL; break;; esac
  [ $(( ($(date +%s) - start) / 60 )) -ge $MAXMIN ] && { echo TIMEOUT; break; }
  sleep 60
done
ssh l40 "cat $D/mh.out; grep -v Warn $D/mh-val50.log | tail -n 32"

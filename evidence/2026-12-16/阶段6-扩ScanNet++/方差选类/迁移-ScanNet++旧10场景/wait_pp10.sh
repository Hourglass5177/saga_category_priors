#!/bin/bash
# 等 l40 上的脚本：$1 = 完成标记，$2 = pid 文件名，$3 = 最长等待分钟数。
# 完成 / 一致性不符 / 主进程消失 / 所有日志 20 分钟没动 / 超时，任一发生就返回
X=/home/hust/3dgs-research/runtime/s7refine
MARK=$1; PIDF=$2; MAXMIN=$3; start=$(date +%s)
while true; do
  s=$(ssh -o ConnectTimeout=20 l40 "cd $X; grep -q $MARK *.out && echo done; ps -p \$(cat $PIDF) > /dev/null || echo gone; [ \$(find . -maxdepth 1 \( -name '*.log' -o -name '*.out' \) -newermt '-20 minutes' | wc -l) -eq 0 ] && echo stall" 2>/dev/null)
  case "$s" in *done*) echo DONE; break;; *diff*) echo SAMEDIFF; break;; *gone*) echo GONE; break;; *stall*) echo STALL; break;; esac
  [ $(( ($(date +%s) - start) / 60 )) -ge $MAXMIN ] && { echo TIMEOUT; break; }
  sleep 90
done
ssh l40 "cd $X; date; cat pp10var.out; tail -n 3 paired-pp10var.log; free -g | sed -n 2p"

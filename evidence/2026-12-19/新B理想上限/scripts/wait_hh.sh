#!/bin/bash
# 等新 B 上限测量：HEADDONE 叫醒；进程消失、20 分钟处理器时间不涨、超过 4 小时也叫醒
last=-1; stall=0
for i in $(seq 1 48); do
  s=$(ssh -o ConnectTimeout=20 l40 'S=/home/hust/3dgs-research/runtime/s11spread
d=$(grep -c HEADDONE $S/head.out 2>/dev/null); a=$(pgrep -f scripts/hh.sh | wc -l)
c=$(ps -o cputimes= -p $(pgrep -d, -f headroom.py) 2>/dev/null | awk "{s+=\$1} END {print s+0}")
echo "done=${d:-0} alive=$a cpu=$c"' 2>/dev/null)
  echo "$(date +%H:%M) $s"
  case "$s" in *done=[1-9]*) echo FINISHED; exit 0;; esac
  case "$s" in *alive=0*) echo "脚本没了但没完成"; exit 3;; esac
  c=$(echo "$s" | sed -n 's/.*cpu=\([0-9]*\).*/\1/p')
  if [ -z "$c" ] || [ "$c" = "$last" ]; then stall=$((stall+1)); else stall=0; fi
  last=$c
  [ $stall -ge 4 ] && { echo "20 分钟处理器时间没涨"; exit 2; }
  sleep 300
done
echo TIMEOUT; exit 4

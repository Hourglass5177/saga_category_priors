#!/bin/bash
# 老师队列改 --settle 60 重启：旧队列已停，先等它留下的在跑任务（参数给出进程号）结束，免得新队列重复启动同一任务；
# 新队列启动时跳过已有完成标记的任务。新队列进程号写进 /root/autodl-tmp/queue.pid 供 v50post-tail2.sh 等待。
set -u
W=/mnt/data/3dgs-research/project/work/scale; T=$W/outputs/teacher; PY=$W/env-saga/bin/python
for p in "$@"; do while kill -0 $p 2>/dev/null; do sleep 20; done; done
cd $W/saga-restart
echo "==== $(date +%H:%M) 重启队列 settle 60 ====" >> $T/spp-v50/queue.log
setsid nohup $PY tools/gpu_queue.py --jobs $T/spp-v50/jobs.jsonl --status $T/spp-v50/queue-status.json \
  --need 10000 --workers 2 --settle 60 --retries 1 --log-dir $T/spp-v50/logs >> $T/spp-v50/queue.log 2>&1 < /dev/null &
echo $! > /root/autodl-tmp/queue.pid
echo "queue restarted $!"

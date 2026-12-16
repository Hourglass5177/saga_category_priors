#!/bin/bash
# 接替 v50post-tail.sh（12-16 21:38）：老师队列的 --settle 从 300 秒改成 60 秒后重启（每启动一个任务要等 settle，
# 88 个任务 × 5 分钟就要 7.3 小时，成了瓶颈；两路主任务峰值 2×9.3G + SAM 3 4.9G 仍放得下 24G）。
# 参数：正在跑的 SAM 3 进程号；新队列进程号由 v50queue-restart.sh 写进 /root/autodl-tmp/queue.pid。先等那个 SAM 3 结束，再续跑 SAM 3 补齐缺帧（失败也续跑），等队列结束后合并基线 B，写 POSTDONE。
set -u
SPID=$1
W=/mnt/data/3dgs-research/project/work/scale; O=$W/outputs; T=$O/teacher; L=$O/benchmark/logs_val50
S8=/home/hust/3dgs-research/runtime/s8val50
PY=$W/env-saga/bin/python; VLM=/home/hust/3dgs-research/envs/vlm/bin/python
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd $W/saga-restart
while kill -0 $SPID 2>/dev/null; do sleep 60; done
for try in 1 2 3 4 5 6; do
  $VLM tools/open_vocab_2d.py --method sam3 --need-mib 4300 --config $S8/scannetpp_val50.json --out $S8/S \
    --scenes $S8/val50.json --prompt-batch 8 >> $L/sam3.log 2>&1
  rc=$?; echo "sam3 try $try rc $rc"
  [ $rc -eq 0 ] && break
  sleep 60
done
echo "sam3 frames $(find $S8/S -name 'frame_*.json' | wc -l)"
until [ -s /root/autodl-tmp/queue.pid ]; do sleep 60; done; QPID=$(cat /root/autodl-tmp/queue.pid)
while kill -0 $QPID 2>/dev/null; do sleep 60; done
echo "queue done"
$PY tools/detect_first_3d.py --pred $S8/S --saga-root $T/spp-v50/saga_root --lift project --overlap 0.3 --route size \
  --base $T/spp-v50/b0 --cache $S8/cache-S --scenes $S8/val50.json --df-score-scale 0.3 --protect-large --df-max-diag 100 \
  --out $S8/B > $L/merge.log 2>&1; echo "merge $?"
echo POSTDONE

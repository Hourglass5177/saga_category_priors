#!/bin/bash
# 接替 v50post-cloud1.sh 的第 5、6 步（12-16 21:4x）：
# SAM 3 改用 --prompt-batch 8：8 个提示词共用一次前向。实测与逐个提示词相比掩码数量、名称一致，
# 平均 IoU 0.995、分数差 ≤ 0.008（bf16 批量数值误差），单帧约快 3 倍。为保持一致，已删掉旧方式跑出的前 45 帧、全部重跑。
# SAM 3 中途失败（如显存不足）就续跑；等老师队列（PID 由参数给出）结束后合并基线 B，写 POSTDONE。
set -u
QPID=$1
W=/mnt/data/3dgs-research/project/work/scale; O=$W/outputs; T=$O/teacher; L=$O/benchmark/logs_val50
S8=/home/hust/3dgs-research/runtime/s8val50
PY=$W/env-saga/bin/python; VLM=/home/hust/3dgs-research/envs/vlm/bin/python
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd $W/saga-restart
echo "==== 21:4x 起改用 --prompt-batch 8 重跑 ====" >> $L/sam3.log
for try in 1 2 3 4 5 6; do
  $VLM tools/open_vocab_2d.py --method sam3 --need-mib 4300 --config $S8/scannetpp_val50.json --out $S8/S \
    --scenes $S8/val50.json --prompt-batch 8 >> $L/sam3.log 2>&1
  rc=$?; echo "sam3 try $try rc $rc"
  [ $rc -eq 0 ] && break
  sleep 60
done
echo "sam3 frames $(find $S8/S -name 'frame_*.json' | wc -l)"
while kill -0 $QPID 2>/dev/null; do sleep 60; done
echo "queue done"
$PY tools/detect_first_3d.py --pred $S8/S --saga-root $T/spp-v50/saga_root --lift project --overlap 0.3 --route size \
  --base $T/spp-v50/b0 --cache $S8/cache-S --scenes $S8/val50.json --df-score-scale 0.3 --protect-large --df-max-diag 100 \
  --out $S8/B > $L/merge.log 2>&1; echo "merge $?"
echo POSTDONE

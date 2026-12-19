#!/bin/bash
# SAM 3 提速对比：同 6 帧，四种设置依次跑，比速度和输出
S=/home/hust/3dgs-research/runtime/s11spread; B=$S/sam3bench; VLM=/home/hust/3dgs-research/envs/vlm/bin/python
W=/mnt/data/3dgs-research/project/work/scale
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd $W/saga-restart; rm -rf $B; mkdir -p $B
F="09c1414f1b/frame_002014 09c1414f1b/frame_005036 09c1414f1b/frame_008057 0d2ee665be/frame_000000 1ada7a0617/frame_003000 21d970d8de/frame_001000"
F2=""; for x in $F; do s=${x%/*}; f=$(ls $W/outputs/benchmark/prepared_val50sp/scenes/$s/fastRecon/dense/sparse/0/images | sed -n "$(( ${#F2} % 50 + 30 ))p"); F2="$F2 $s/${f%.jpg}"; done
echo "frames $F2"
run() { n=$1; shift; t0=$(date +%s); $VLM tools/open_vocab_2d.py --method sam3 --need-mib 4300 --config $S/scannetpp_val50sp.json --out $B/$n --frames $F2 "$@" > $B/$n.log 2>&1; echo "$n rc $? 总秒 $(( $(date +%s) - t0 ))"; grep "masks," $B/$n.log; }
run A --prompt-batch 8
run B --prompt-batch 8 --fast
run C --prompt-batch 43 --fast
run D --prompt-batch 43 --fast --compile
echo BENCHDONE

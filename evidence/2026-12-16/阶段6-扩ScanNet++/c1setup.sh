#!/bin/bash
# cloud1：等包到齐 -> 校验 -> 解到与 l40 相同的绝对路径 -> 测环境 -> 起训练；第二批到齐后起后处理和修边评测
X=/root/autodl-tmp/xfer; SUMS=/root/autodl-tmp/SHA256SUMS.l40
W=/mnt/data/3dgs-research/project/work/scale; O=$W/outputs; H=/home/hust/3dgs-research
PY=$W/env-saga/bin/python; VLM=$H/envs/vlm/bin/python
mkdir -p $O $H/envs $H/models $H/cloud-root/autodl-tmp/saga/workspace/saga $H/runtime/s8val50
declare -A SIZE=([code]=857770568 [data]=2859101820 [envsaga]=6949035890 [weights]=3021334723 [sam3]=3194688816 [vlm]=3592145251)
declare -A DEST=([code]=$W [data]=$O [envsaga]=$W [weights]=$H/cloud-root/autodl-tmp/saga/workspace/saga [sam3]=$H/models [vlm]=$H/envs)
unpack() {
  local n=$1 f=$X/$1.tar.zst
  until [ -f $f ] && [ $(stat -c %s $f) = ${SIZE[$n]} ]; do sleep 30; done
  sleep 5
  if ! (cd $X && grep " $n.tar.zst$" $SUMS | sha256sum -c --quiet -); then echo "$n CHECKSUM-FAIL $(date +%H:%M)"; return 1; fi
  zstd -dc $f | tar -C ${DEST[$n]} -xf -; echo "unpacked $n ${PIPESTATUS[1]} $(date +%H:%M)"
}
unpack code; unpack data; unpack envsaga || exit 1
$PY -c "
import torch; print('torch', torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))
import diff_gaussian_rasterization, diff_gaussian_rasterization_contrastive_f, diff_gaussian_rasterization_depth, simple_knn._C, segment_anything, hdbscan
x = torch.randn(1000, 3, device='cuda'); print('cuda ok', float(x.sum()))
" || { echo ENVSAGA-FAIL; exit 1; }
nohup bash /root/autodl-tmp/v50train-cloud1.sh > $O/benchmark/logs_val50/train.out 2>&1 < /dev/null &
echo "train started $(date +%H:%M)"
unpack weights; unpack sam3; unpack vlm || exit 1
$VLM -c "import torch, transformers; print('vlm', torch.__version__, transformers.__version__, torch.cuda.is_available()); from transformers import Sam3Model" || { echo VLM-FAIL; exit 1; }
nohup bash /root/autodl-tmp/v50post-cloud1.sh > $O/benchmark/logs_val50/post.out 2>&1 < /dev/null &
nohup bash /root/autodl-tmp/v50refine.sh > $H/runtime/s8val50/refine.out 2>&1 < /dev/null &
echo "post+refine started $(date +%H:%M)"
echo SETUPDONE

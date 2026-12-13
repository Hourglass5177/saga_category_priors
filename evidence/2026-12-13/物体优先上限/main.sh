#!/bin/bash
set -u
W=/mnt/data/3dgs-research/project/work/scale; R=/home/hust/3dgs-research/runtime/teacher; T=$W/outputs/teacher; V=$T/v5; O=$V/objfirst
cd $W/saga-restart; PY=../env-saga/bin/python; GT=$W/outputs/benchmark/gt_saga20
echo "{\"scenes\": [\"618310ed87\", \"8e6ff28354\"]}" > $O/two.json
for s in 618310ed87 8e6ff28354; do bash $V/v5train.sh objfirst $s -r 2 --object-masks $O/masks/$s.npz; done
echo TRAINDONE
# 探针：三组同一口径
for a in r0 r1a objfirst; do
  M=""; [ $a != r0 ] && M="--models $V/recon/$a"
  $PY tools/recon_small_probe.py --gt $GT --saga-root $T/spp-t1h/saga_root --scenes $O/two.json --sh-degree 3 $M --object-masks $O/masks --label $a --output $O/probe-$a.json > $O/probe-$a.log 2>&1; echo "probe $a $?"
done
# 下游（尺度 -> 特征 -> 导出修复 / 投票候选 -> 评测）
bash $V/v5down.sh objfirst $O/two.json "$V/recon/objfirst/SID/point_cloud/iteration_30000/scene_point_cloud.ply"
# 原重建、标准加密在同样两个场景上的评测（用现有预测）
for p in "r0-fix $R/step1/spp/fix $T/spp-t1h/saga_root" "r0-cstar $T/v4/dev-cstar/spp $T/spp-t1h/saga_root" "r1a-fix $V/down/r1a/fix $V/root/r1a" "r1a-cstar $V/down/r1a/cstar $V/root/r1a" "objfirst-fix $V/down/objfirst/fix $V/root/objfirst" "objfirst-cstar $V/down/objfirst/cstar $V/root/objfirst"; do
  set -- $p; $PY tools/eval_protocol.py --predictions $2 --gt $GT --saga-root $3 --scenes $O/two.json --min-mapped 0.85 --bootstrap 200 --skip-strata --output $O/eval-$1.json > $O/eval-$1.log 2>&1; echo "eval $1 $?"
done
# 对比图
for s in 618310ed87 8e6ff28354; do
  $PY tools/vis_recon_small.py --gt $GT/$s.npz --ply original=$(readlink -f $T/spp-t1h/saga_root/$s/output_models/point_cloud/iteration_30000/scene_point_cloud.ply) --ply standard=$V/recon/r1a/$s/point_cloud/iteration_30000/scene_point_cloud.ply --ply objfirst=$V/recon/objfirst/$s/point_cloud/iteration_30000/scene_point_cloud.ply --output $O/vis-$s.png --title $s --max-objects 10 > /dev/null 2>&1
done
echo MAINDONE

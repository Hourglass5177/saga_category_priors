#!/bin/bash
# 3DGS 训完后：配置 -> 半分辨率 -> SAGA20 真值 -> 老师管线队列（b1/b0，3 路）-> 等 SAM 3 -> 基线 B 合并（与 val50 同参）
set -u
W=/mnt/data/3dgs-research/project/work/scale; O=$W/outputs; T=$O/teacher; M=$O/scannetpp/mirror
PREP=$O/benchmark/prepared_tr; L=$O/benchmark/logs_tr; S9=/home/hust/3dgs-research/runtime/s9tr; mkdir -p $S9
PY=$W/env-saga/bin/python
WT=/home/hust/3dgs-research/cloud-root/autodl-tmp/saga/workspace/saga/weights
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
cd $W/saga-restart
until grep -q TRAINDONE $L/train-a.out && grep -q TRAINDONE $L/train-b.out; do sleep 120; done
# 1. 配置：只收 3DGS 训好、准备自检通过的场景
python3 - << PYEOF
import json, pathlib
prep = pathlib.Path("$PREP/scenes"); scenes = {}
for sid in open("$M/zn/tr45.txt").read().split():
    d = prep / sid
    rep = d / "scannetpp_prep_report.json"
    ply = d / "output_models/point_cloud/iteration_30000/scene_point_cloud.ply"
    if rep.is_file() and json.load(open(rep))["checks"]["passed"] and ply.exists():
        scenes[sid] = str(d)
cfg = {"description": "ScanNet++ 官方 train 中随机 45 场景（种子 0；不在先验 scannetpp-train-ex45 中）。图片来自 zipnerf 镜像原分辨率 jpg，位姿为官方 iPhone 位姿；口径同 val50：前 1200 帧内 120 帧、1920x1440、3DGS sh 3",
       "sh_degree": 3, "gt_raw": "$O/benchmark/gt_raw_tr", "gt_saga20": "$O/benchmark/gt_saga20_tr", "scenes": scenes}
pathlib.Path("$S9/scannetpp_tr.json").write_text(json.dumps(cfg, indent=1))
pathlib.Path("$S9/tr.json").write_text(json.dumps({"scenes": sorted(scenes)}))
print("scenes kept", len(scenes))
PYEOF
# 2. 半分辨率副本
$PY tools/scannetpp_downscale_scenes.py --config $S9/scannetpp_tr.json --scale 0.5 --out $O/benchmark/scenes_half_tr \
  --config-out $S9/scannetpp_tr_half.json > $L/downscale.log 2>&1; echo "downscale $?"
# 3. SAGA20 真值
$PY tools/scannetpp_saga20_gt.py --gt-raw $O/benchmark/gt_raw_tr --scenes $S9/scannetpp_tr.json \
  --output $O/benchmark/gt_saga20_tr > $L/saga20.log 2>&1; echo "saga20 $?"
# 4. 老师管线（与 spp-v50 同参）
mkdir -p $T/spp-tr
$PY tools/make_teacher_jobs.py --scenes $S9/scannetpp_tr_half.json --run spp-tr --out-root $T/spp-tr \
  --jobs $T/spp-tr/jobs.jsonl --python $PY --weights $WT --pythonpath $W/saga/third_party/GroundingDINO \
  --sh-degree 3 --rotate none --label-mode span --feature-iterations 0 --seed 42 --need-mib 10000 --postprocess-need-mib 3500 \
  --gt $O/benchmark/gt_saga20_tr --min-mapped 0.80 > $L/make_jobs.log 2>&1; echo "jobs $?"
$PY tools/gpu_queue.py --jobs $T/spp-tr/jobs.jsonl --status $T/spp-tr/queue-status.json \
  --need 10000 --workers 3 --settle 60 --retries 1 --log-dir $T/spp-tr/logs > $T/spp-tr/queue.log 2>&1 < /dev/null
echo "queue $?"
until grep -q SAM3DONE $L/sam3.out; do sleep 60; done
# 5. 基线 B（与 s-p-c100-k0 / val50 同参）
$PY tools/detect_first_3d.py --pred $S9/S --saga-root $T/spp-tr/saga_root --lift project --overlap 0.3 --route size \
  --base $T/spp-tr/b0 --cache $S9/cache-S --scenes $S9/tr.json --df-score-scale 0.3 --protect-large --df-max-diag 100 \
  --out $S9/B > $L/merge.log 2>&1; echo "merge $?"
echo POSTDONE

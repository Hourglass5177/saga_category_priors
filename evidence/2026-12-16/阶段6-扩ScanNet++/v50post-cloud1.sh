#!/bin/bash
# 3DGS 训完后：配置 -> 半分辨率 -> SAGA20 真值 -> 老师管线队列（b1/b0）+ SAM 3 检测 -> 基线 B 合并
# cloud1（4090D 24G）版：python3 换成环境里的 python；老师管线两路并行（实测单场景 b1 显存峰值 9254 MiB、b0 3032 MiB，需求设 10000 / 3500）
set -u
W=/mnt/data/3dgs-research/project/work/scale; O=$W/outputs; T=$O/teacher; M=$O/scannetpp/mirror
PREP=$O/benchmark/prepared_val50; L=$O/benchmark/logs_val50; R=/home/hust/3dgs-research/runtime/ovd2d
S8=/home/hust/3dgs-research/runtime/s8val50; mkdir -p $S8
PY=$W/env-saga/bin/python; VLM=/home/hust/3dgs-research/envs/vlm/bin/python
WT=/home/hust/3dgs-research/cloud-root/autodl-tmp/saga/workspace/saga/weights
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
cd $W/saga-restart
until grep -q TRAINDONE $L/train.out && grep -q PREPDONE $L/prep.out; do sleep 120; done
# 1. 配置：只收 3DGS 训好、准备自检通过的场景
$PY - << PYEOF
import json, pathlib
prep = pathlib.Path("$PREP/scenes"); scenes = {}
for sid in open("$M/nvs_sem_val.txt").read().split():
    d = prep / sid
    rep = d / "scannetpp_prep_report.json"
    ply = d / "output_models/point_cloud/iteration_30000/scene_point_cloud.ply"
    if rep.is_file() and json.load(open(rep))["checks"]["passed"] and ply.exists():
        scenes[sid] = str(d)
cfg = {"description": "ScanNet++ 官方 nvs_sem_val 50 场景（镜像数据，与 Tail3DGS-Bench v1 同口径：iPhone 120 帧 stride 10、1920x1440、3DGS sh 3）",
       "sh_degree": 3, "gt_raw": "$O/benchmark/gt_raw_val50", "gt_saga20": "$O/benchmark/gt_saga20_val50", "scenes": scenes}
pathlib.Path("$S8/scannetpp_val50.json").write_text(json.dumps(cfg, indent=1))
pathlib.Path("$S8/val50.json").write_text(json.dumps({"scenes": sorted(scenes)}))
print("scenes kept", len(scenes))
PYEOF
# 2. 半分辨率副本
$PY tools/scannetpp_downscale_scenes.py --config $S8/scannetpp_val50.json --scale 0.5 --out $O/benchmark/scenes_half_val50 \
  --config-out $S8/scannetpp_val50_half.json > $L/downscale.log 2>&1; echo "downscale $?"
# 3. SAGA20 真值（并报告高斯对齐比例）
$PY tools/scannetpp_saga20_gt.py --gt-raw $O/benchmark/gt_raw_val50 --scenes $S8/scannetpp_val50.json \
  --output $O/benchmark/gt_saga20_val50 > $L/saga20.log 2>&1; echo "saga20 $?"
# 4. 老师管线（与 spp-t1h 同参）
mkdir -p $T/spp-v50
$PY tools/make_teacher_jobs.py --scenes $S8/scannetpp_val50_half.json --run spp-v50 --out-root $T/spp-v50 \
  --jobs $T/spp-v50/jobs.jsonl --python $PY --weights $WT --pythonpath $W/saga/third_party/GroundingDINO \
  --sh-degree 3 --rotate none --label-mode span --feature-iterations 0 --seed 42 --need-mib 10000 --postprocess-need-mib 3500 \
  --gt $O/benchmark/gt_saga20_val50 --min-mapped 0.85 > $L/make_jobs.log 2>&1; echo "jobs $?"
setsid nohup $PY tools/gpu_queue.py --jobs $T/spp-v50/jobs.jsonl --status $T/spp-v50/queue-status.json \
  --need 10000 --workers 2 --settle 300 --retries 1 --log-dir $T/spp-v50/logs > $T/spp-v50/queue.log 2>&1 < /dev/null &
qpid=$!
# 5. SAM 3 检测（全分辨率图，输出半分辨率掩码；与 $R/S 同参）
$VLM tools/open_vocab_2d.py --method sam3 --need-mib 4300 --config $S8/scannetpp_val50.json --out $S8/S \
  --scenes $S8/val50.json > $L/sam3.log 2>&1; echo "sam3 $?"
wait $qpid; echo "queue done"
# 6. 基线 B（与 s-p-c100-k0 同参）
$PY tools/detect_first_3d.py --pred $S8/S --saga-root $T/spp-v50/saga_root --lift project --overlap 0.3 --route size \
  --base $T/spp-v50/b0 --cache $S8/cache-S --scenes $S8/val50.json --df-score-scale 0.3 --protect-large --df-max-diag 100 \
  --out $S8/B > $L/merge.log 2>&1; echo "merge $?"
echo POSTDONE

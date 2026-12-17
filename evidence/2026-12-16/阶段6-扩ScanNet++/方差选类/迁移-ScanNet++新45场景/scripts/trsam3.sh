#!/bin/bash
# 场景准备完就跑 SAM 3（与 3DGS 训练并行）：全分辨率图，输出半分辨率掩码；--prompt-batch 8（与逐个提示词结果平均 IoU 0.995）
set -u
W=/mnt/data/3dgs-research/project/work/scale; O=$W/outputs; M=$O/scannetpp/mirror
PREP=$O/benchmark/prepared_tr; L=$O/benchmark/logs_tr; S9=/home/hust/3dgs-research/runtime/s9tr; mkdir -p $S9
VLM=/home/hust/3dgs-research/envs/vlm/bin/python
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd $W/saga-restart
until grep -q PREPDONE $L/prep.out; do sleep 60; done
python3 - << PYEOF
import json, pathlib
prep = pathlib.Path("$PREP/scenes"); scenes = {}
for sid in open("$M/zn/tr45.txt").read().split():
    rep = prep / sid / "scannetpp_prep_report.json"
    if rep.is_file() and json.load(open(rep))["checks"]["passed"]:
        scenes[sid] = str(prep / sid)
pathlib.Path("$S9/cfg-prep.json").write_text(json.dumps({"scenes": scenes}, indent=1))
pathlib.Path("$S9/prep-ok.json").write_text(json.dumps({"scenes": sorted(scenes)}))
print("prep ok", len(scenes))
PYEOF
for try in 1 2 3 4 5 6; do
  $VLM tools/open_vocab_2d.py --method sam3 --need-mib 4300 --config $S9/cfg-prep.json --out $S9/S \
    --scenes $S9/prep-ok.json --prompt-batch 8 >> $L/sam3.log 2>&1
  rc=$?; echo "sam3 try $try rc $rc"
  [ $rc -eq 0 ] && break
  sleep 60
done
echo "sam3 frames $(find $S9/S -name 'frame_*.json' | wc -l)"
echo SAM3DONE

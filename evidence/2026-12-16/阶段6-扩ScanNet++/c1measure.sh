#!/bin/bash
# 量老师管线单场景显存峰值和耗时（临时目录，用一个已训好的场景；量完删目录）
W=/mnt/data/3dgs-research/project/work/scale; O=$W/outputs; PY=$W/env-saga/bin/python
WT=/home/hust/3dgs-research/cloud-root/autodl-tmp/saga/workspace/saga/weights
S=/root/autodl-tmp/scratch-teacher; sid=7b6477cb95
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
until grep -q "unpacked weights" /root/autodl-tmp/setup.log; do sleep 20; done
rm -rf $S; mkdir -p $S; cd $W/saga-restart
$PY - << PYEOF
import json
cfg = {"sh_degree": 3, "gt_raw": "$O/benchmark/gt_raw_val50", "gt_saga20": "$O/benchmark/gt_saga20_val50",
       "scenes": {"$sid": "$O/benchmark/prepared_val50/scenes/$sid"}}
json.dump(cfg, open("$S/one.json", "w"), indent=1)
PYEOF
$PY tools/scannetpp_downscale_scenes.py --config $S/one.json --scale 0.5 --out $S/half --config-out $S/one_half.json > $S/downscale.log 2>&1; echo "downscale $?"
$PY tools/make_teacher_jobs.py --scenes $S/one_half.json --run scratch --out-root $S/t --jobs $S/jobs.jsonl --python $PY --weights $WT \
  --pythonpath $W/saga/third_party/GroundingDINO --sh-degree 3 --rotate none --label-mode span --feature-iterations 0 --seed 42 --need-mib 14000 > $S/make_jobs.log 2>&1; echo "jobs $?"
$PY - $S/jobs.jsonl $S << 'PYEOF'
import json, os, subprocess, sys, time
jobs = [json.loads(l) for l in open(sys.argv[1])]
for j in jobs:
    if not (j["name"].endswith("-b1") or j["name"].endswith("-b0")):
        continue
    env = dict(os.environ); env.update(j.get("env", {}))
    t0 = time.time(); peak = 0
    p = subprocess.Popen(j["cmd"], cwd=j["cwd"], env=env, stdout=open(f"{sys.argv[2]}/{j['name']}.log", "w"), stderr=subprocess.STDOUT)
    while p.poll() is None:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
        tot = 0
        for line in out.strip().splitlines():
            pid, mem = [x.strip() for x in line.split(",")]
            try:
                cmd = open(f"/proc/{pid}/cmdline", "rb").read().decode(errors="ignore")
            except OSError:
                continue
            if "scratch-teacher" in cmd:
                tot += int(mem)
        peak = max(peak, tot); time.sleep(2)
    print(j["name"], "rc", p.returncode, "peak_mib", peak, "secs", round(time.time() - t0), flush=True)
PYEOF
echo MEASUREDONE

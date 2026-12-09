#!/bin/bash
set -u
W=/mnt/data/3dgs-research/project/work/scale; R=/home/hust/3dgs-research/runtime/teacher; T=$W/outputs/teacher; V=$T/v5
SC=$R/refin/spp-dev.json; SCENES=$(python3 -c "import json;print(\" \".join(json.load(open(\"$SC\"))[\"scenes\"]))")
until grep -q S1TRAINDONE $V/s1train.log; do sleep 60; done
# pre-registered R1* rule: max scene Gaussians <= 2M, then highest small-GT support_2cm median, tie -> r1a
SEL=$(python3 - <<PY
import json
best=None
for arm in ["r1a","r1b"]:
    try: s=json.load(open("$V/probe/%s-dev.json"%arm))["summary"]
    except Exception: continue
    if s["gaussians_max_scene"]>2_000_000: continue
    if best is None or s["support_2cm_median"]>best[1]: best=(arm,s["support_2cm_median"])
print(best[0] if best else "none")
PY
)
echo "R1star=$SEL"; echo $SEL > $V/r1star.txt
if [ "$SEL" = none ]; then echo "both R1 arms exceed 2M; stop for threshold bisection"; echo S2CHAINSTOP; exit 0; fi
if [ $SEL = r1a ]; then RES=2; else RES=1; fi
for arm in r2 r2np r2rand; do
  case $arm in r2) F="--focus-mode mask"; M=prior;; r2np) F="--focus-mode mask"; M=off;; r2rand) F="--focus-mode random --focus-seed 0"; M=prior;; esac
  for s in $SCENES; do bash $V/v5train.sh $arm $s -r $RES $F --focus-masks $V/focus/$M/$s.npz; done
  cd $W/saga-restart; ../env-saga/bin/python tools/recon_small_probe.py --gt $W/outputs/benchmark/gt_saga20 --saga-root $T/spp-t1h/saga_root --scenes $SC --sh-degree 3 --models $V/recon/$arm --label $arm --output $V/probe/$arm-dev.json > $V/probe/$arm-dev.log 2>&1; echo "probe $arm $?"
done
echo S2TRAINDONE
for arm in $SEL r2 r2np r2rand; do
  ok=$(python3 -c "import json;print(int(json.load(open(\"$V/probe/$arm-dev.json\"))[\"summary\"][\"gaussians_max_scene\"]<=2000000))")
  if [ "$ok" = 1 ]; then bash $V/v5down.sh $arm $SC "$V/recon/$arm/SID/point_cloud/iteration_30000/scene_point_cloud.ply"; else echo "$arm over budget, no downstream"; fi
done
echo S2CHAINDONE

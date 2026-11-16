#!/bin/bash
# P2a: rerun the 0.8 m clustering for four host-absorbed targets with centres
# saved, then classify each as assignment competition vs clustering merge.
set -euo pipefail
W=${W:-/mnt/data/3dgs-research/project/work/scale}
S=${S:-/mnt/data/3dgs-research/project/cloud-root/autodl-tmp/saga/data/scannet-saga}
PY=${PY:-$W/venv/bin/python}
ROOT=${ROOT:-$W/outputs/fix-20261115-p2a}
cd "$W/saga"
mkdir -p "$ROOT/centers" "$ROOT/repro" "$ROOT/probes" "$ROOT/logs"

TARGETS="scene0356_02:9 scene0389_00:29 scene0652_00:9 scene0050_00:25"
SMALL=$(python3 -c "import json;print(' '.join(json.load(open('$W/scenes_small.json'))['scenes']))")
for item in $TARGETS; do
  scene=${item%%:*}
  gt=${item##*:}
  case " $SMALL " in
    *" $scene "*) root=$W/scroot_amg ;;
    *) root=$W/scroot_ext ;;
  esac
  if [ ! -f "$ROOT/centers/$scene.npz" ]; then
    "$PY" tools/scale_adaptive_cluster.py --saga-root "$root" --scene "$scene" \
      --mode a0 --class-mode fused \
      --class-priors configs/baseline/metric-priors-train-v2.json \
      --label-features "$W/label_features.npy" --tile-size 0.8 --tile-sample 2000 \
      --tile-halo 0.6 --centers-out "$ROOT/centers/$scene.npz" \
      --out "$ROOT/repro/$scene" >> "$ROOT/logs/repro.log" 2>&1
  fi
  "$PY" tools/host_ownership_probe.py --scene "$scene" --gt-instance "$gt" \
    --centers "$ROOT/centers/$scene.npz" \
    --predictions "$W/outputs/fix-20261115-full/all70_clip" \
    --gt "$W/outputs/gt" --saga-root "$S" --repro "$ROOT/repro/$scene" \
    --output "$ROOT/probes/${scene}_${gt}.json" >> "$ROOT/logs/probe.log" 2>&1
  echo "probed $scene gt $gt"
done
echo P2A_HOST_PROBE_DONE

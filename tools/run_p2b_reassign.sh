#!/bin/bash
# P2b diagnostic: claim host Gaussians with candidate small centres at a margin,
# using the actual feature+space assignment score.  GT is used only for damage.
set -euo pipefail
W=${W:-/mnt/data/3dgs-research/project/work/scale}
S=${S:-/mnt/data/3dgs-research/project/cloud-root/autodl-tmp/saga/data/scannet-saga}
PY=${PY:-$W/venv/bin/python}
P2A=${P2A:-$W/outputs/fix-20261115-p2a}
ROOT=${ROOT:-$W/outputs/fix-20261115-p2b}
cd "$W/saga"
mkdir -p "$ROOT" "$ROOT/logs"

TARGETS="scene0356_02:9 scene0389_00:29 scene0652_00:9 scene0050_00:25"
for item in $TARGETS; do
  scene=${item%%:*}
  gt=${item##*:}
  "$PY" tools/ownership_reassign.py --scene "$scene" --gt-instance "$gt" \
    --centers "$P2A/centers/$scene.npz" \
    --predictions "$W/outputs/fix-20261115-full/all70_clip" \
    --gt "$W/outputs/gt" --saga-root "$S" \
    --output "$ROOT/reassign_${scene}_${gt}.json" >> "$ROOT/logs/reassign.log" 2>&1
  echo "reassigned $scene gt $gt"
done
"$PY" - "$ROOT" <<'PY'
import glob, json, sys
from pathlib import Path
ROOT = Path(sys.argv[1])
for path in sorted(ROOT.glob("reassign_*.json")):
    d = json.loads(path.read_text())
    best = d["best_low_damage"]
    print(d["scene"], d["gt_instance"], d["gt_class"], "| target", d["target_support"],
          "host", d["host_support"], "| low-damage", best)
PY
echo P2B_REASSIGN_DONE

#!/usr/bin/env bash
# Reproduce teacher B0/B1 on the fixed 48-scene reference list.
# B0 disables the semantic small-object branch; B1 uses postprocess.py defaults.
set -euo pipefail
W=${W:-/mnt/data/3dgs-research/project/work/scale}
S=${S:-/mnt/data/3dgs-research/project/cloud-root/autodl-tmp/saga/data/scannet-saga}
PY=${PY:-$W/env-saga/bin/python}
ROOT=${ROOT:-$W/outputs/repro-20261118}
SEEDS=${SEEDS:-42}
SCENES=${SCENES:-$W/saga/configs/baseline/phase1-scenes.json}
cd "$W/saga"
for seed in $SEEDS; do
  for arm in b0 b1; do
    out="$ROOT/${arm}-seed${seed}"
    if [ -f "$out/summary.json" ]; then
      echo "skip $arm seed $seed (complete)"
      continue
    fi
    extra="--seed $seed"
    if [ "$arm" = "b0" ]; then extra="--disable_other_classes $extra"; fi
    echo "run $arm seed $seed"
    "$PY" tools/run_b0.py --base "$S" --output "$out" --scenes "$SCENES" \
      --extra "$extra" > "$W/logs/repro_${arm}_seed${seed}.log" 2>&1 || true
  done
done
echo REPRO_DONE

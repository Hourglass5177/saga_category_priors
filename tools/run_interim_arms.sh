#!/bin/bash
# Descriptive five-arm run on the interim CLIP baseline.
# B1 is NOT evaluated here: the old C parameters were tuned on dev70, which
# overlaps hold_space on 19/23 scenes.  These numbers only show how much of the
# old +2 survives uniform CLIP naming.
set -euo pipefail
W=${W:-/mnt/data/3dgs-research/project/work/scale}
S=${S:-/mnt/data/3dgs-research/project/cloud-root/autodl-tmp/saga/data/scannet-saga}
PY=${PY:-$W/venv/bin/python}
ROOT=$W/outputs/fix-20261115
cd "$W/saga"
mkdir -p "$ROOT/evals" "$ROOT/logs"

for arm in none union class shuffle; do
  extra=""
  if [ "$arm" = "class" ]; then
    extra="--clip-scores $W/outputs/blob_scores_all.json"
  elif [ "$arm" = "shuffle" ]; then
    extra="--clip-scores $W/outputs/blob_scores_all.json --seed 7"
  fi
  "$PY" tools/noise_rescue.py --predictions "$ROOT/all70_clip_interim" \
    --scenes "$W/scratch/hold_space.json" --xyz-root "$S" --size-mode "$arm" \
    --min-points 40 --max-aspect 2.0 --max-ratio 1.3 --class-threshold 0.4 \
    $extra --out "$ROOT/sp_${arm}_clip_interim" >> "$ROOT/logs/arms_${arm}.log" 2>&1
  "$PY" tools/check_predictions.py --predictions "$ROOT/sp_${arm}_clip_interim" \
    --scenes "$W/scratch/hold_space.json" --base "$W/outputs/sp_${arm}" \
    --require-naming --output "$ROOT/evals/check_sp_${arm}_clip_interim.json"
  "$PY" tools/target_eval.py --predictions "$ROOT/sp_${arm}_clip_interim" \
    --gt "$W/outputs/gt" --saga-root "$S" --scenes "$W/scratch/hold_space.json" \
    --formation --class-aware --output "$ROOT/evals/eval_sp_${arm}_clip_interim.json"
  "$PY" tools/ap_eval.py --predictions "$ROOT/sp_${arm}_clip_interim" \
    --scenes "$W/scratch/hold_space.json" --xyz-root "$S" \
    --naming "$ROOT/naming_hold_interim.json" --confidence margin \
    --missing-confidence support --output "$ROOT/evals/apfix_${arm}_clip_interim.json"
  cp "$ROOT/evals/eval_sp_${arm}_clip_interim.json" "$ROOT/evals/eval_sp_${arm}_clip.json"
  cp "$ROOT/evals/apfix_${arm}_clip_interim.json" "$ROOT/evals/apfix_${arm}_clip.json"
done

"$PY" tools/perm_test.py --predictions "$ROOT/all70_clip_interim" \
  --scenes "$W/scratch/hold_space.json" --clip-scores "$W/outputs/blob_scores_all.json" \
  --gt "$W/outputs/gt" --threshold 0.4 --draws 50 \
  --output "$ROOT/evals/perm_hold_clip.json" >> "$ROOT/logs/perm_clip.log" 2>&1

"$PY" tools/summarize_baseline.py --root "$ROOT" \
  --output "$ROOT/evals/baseline_summary.json"
echo INTERIM_ARMS_DONE

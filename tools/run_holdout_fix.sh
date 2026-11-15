#!/bin/bash
# Holdout-only baseline repair; runs while the GPU is busy.  dev26 candidate CLIP
# is skipped and must be run later by run_baseline_fix.sh.
set -euo pipefail
W=${W:-/mnt/data/3dgs-research/project/work/scale}
S=${S:-/mnt/data/3dgs-research/project/cloud-root/autodl-tmp/saga/data/scannet-saga}
PY=${PY:-$W/venv/bin/python}
ROOT=$W/outputs/fix-20261115
cd "$W/saga"
mkdir -p "$ROOT/evals" "$ROOT/logs"

for path in "$W/outputs/naming_ext.json" "$W/outputs/blob_scores_all.json" \
            "$W/outputs/all70" "$W/scratch/hold_space.json"; do
  [ -e "$path" ] || { echo "missing input: $path" >&2; exit 1; }
done

"$PY" - "$W" "$ROOT" <<'PY'
import json, os, sys
W, ROOT = sys.argv[1], sys.argv[2]
naming = json.load(open(f"{W}/outputs/naming_ext.json", encoding="utf-8"))
ext44 = sorted({row["scene"] for row in naming["rows"]})
hold = json.load(open(f"{W}/scratch/hold_space.json", encoding="utf-8"))["scenes"]
assert len(ext44) == 44, len(ext44)
assert set(hold) <= set(ext44)
json.dump({"scenes": ext44}, open(f"{ROOT}/scenes_ext44.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
json.dump({"scenes": hold}, open(f"{ROOT}/scenes_hold.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
print(json.dumps({"ext44": len(ext44), "hold": len(hold)}))
PY

"$PY" tools/fuse_naming.py --naming "$W/outputs/naming_ext.json" \
  --predictions "$W/outputs/all70" --scenes "$ROOT/scenes_ext44.json" \
  --xyz-root "$S" --weight 1.0 --out "$ROOT/ext44_clip" \
  >> "$ROOT/logs/fuse_ext44.log" 2>&1

"$PY" - "$ROOT" <<'PY'
import json, os, sys
from pathlib import Path
ROOT = Path(sys.argv[1])
for scene in sorted(os.listdir(ROOT / "ext44_clip")):
    path = ROOT / "ext44_clip" / scene / "output.json"
    if not path.is_file():
        continue
    payload = json.loads(path.read_text(encoding="utf-8"))
    changed = 0
    for entry in payload.get("instances", {}).values():
        if not str(entry.get("naming", "")).strip():
            entry["naming"] = "fused"
            changed += 1
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    print(f"{scene}: tagged {changed} unchanged instances", flush=True)
PY

"$PY" tools/check_predictions.py --predictions "$ROOT/ext44_clip" \
  --scenes "$ROOT/scenes_ext44.json" --base "$W/outputs/all70" --require-naming \
  --output "$ROOT/evals/check_ext44_clip.json"

for arm in none union class shuffle; do
  extra=""
  if [ "$arm" = "class" ]; then
    extra="--clip-scores $W/outputs/blob_scores_all.json"
  elif [ "$arm" = "shuffle" ]; then
    extra="--clip-scores $W/outputs/blob_scores_all.json --seed 7"
  fi
  "$PY" tools/noise_rescue.py --predictions "$ROOT/ext44_clip" \
    --scenes "$W/scratch/hold_space.json" --xyz-root "$S" --size-mode "$arm" \
    --min-points 40 --max-aspect 2.0 --max-ratio 1.3 --class-threshold 0.4 \
    $extra --out "$ROOT/sp_${arm}_clip" >> "$ROOT/logs/rescue_${arm}.log" 2>&1
  "$PY" tools/check_predictions.py --predictions "$ROOT/sp_${arm}_clip" \
    --scenes "$W/scratch/hold_space.json" --base "$W/outputs/sp_${arm}" \
    --require-naming --output "$ROOT/evals/check_sp_${arm}_clip.json"
done

"$PY" tools/target_eval.py --predictions "$ROOT/ext44_clip" --gt "$W/outputs/gt" \
  --saga-root "$S" --scenes "$W/scratch/hold_space.json" --formation --class-aware \
  --output "$ROOT/evals/eval_sp_base_clip.json"
for arm in none union class shuffle; do
  "$PY" tools/target_eval.py --predictions "$ROOT/sp_${arm}_clip" --gt "$W/outputs/gt" \
    --saga-root "$S" --scenes "$W/scratch/hold_space.json" --formation --class-aware \
    --output "$ROOT/evals/eval_sp_${arm}_clip.json"
  "$PY" tools/ap_eval.py --predictions "$ROOT/sp_${arm}_clip" \
    --scenes "$W/scratch/hold_space.json" --xyz-root "$S" \
    --naming "$W/outputs/naming_ext.json" --confidence margin \
    --missing-confidence support --output "$ROOT/evals/apfix_${arm}_clip.json"
done
"$PY" tools/ap_eval.py --predictions "$ROOT/ext44_clip" \
  --scenes "$W/scratch/hold_space.json" --xyz-root "$S" \
  --naming "$W/outputs/naming_ext.json" --confidence margin \
  --missing-confidence support --output "$ROOT/evals/apfix_base_clip.json"

"$PY" tools/perm_test.py --predictions "$ROOT/ext44_clip" \
  --scenes "$W/scratch/hold_space.json" --clip-scores "$W/outputs/blob_scores_all.json" \
  --gt "$W/outputs/gt" --threshold 0.4 --draws 100 \
  --output "$ROOT/evals/perm_hold_clip.json" >> "$ROOT/logs/perm_clip.log" 2>&1

"$PY" tools/summarize_baseline.py --root "$ROOT" \
  --output "$ROOT/evals/baseline_summary.json"
echo HOLDOUT_FIX_DONE

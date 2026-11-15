#!/bin/bash
# Rename the base instances of the existing C/D arms with the same CLIP naming
# used by the interim base.  The rescued instances already carry CLIP classes;
# their members are untouched.  This is the minimal paired C/D comparison.
set -euo pipefail
W=${W:-/mnt/data/3dgs-research/project/work/scale}
S=${S:-/mnt/data/3dgs-research/project/cloud-root/autodl-tmp/saga/data/scannet-saga}
PY=${PY:-$W/venv/bin/python}
ROOT=$W/outputs/fix-20261115
cd "$W/saga"

for arm in class shuffle; do
  "$PY" tools/fuse_naming.py --naming "$ROOT/naming_hold_interim.json" \
    --predictions "$W/outputs/sp_${arm}" --scenes "$W/scratch/hold_space.json" \
    --xyz-root "$S" --weight 1.0 --out "$ROOT/sp_${arm}_clip_interim" \
    >> "$ROOT/logs/rename_${arm}.log" 2>&1
  "$PY" - "$ROOT" "$arm" "$W" <<'PY'
import json, os, shutil, sys
from pathlib import Path
ROOT, arm, W = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
hold = json.load(open(W / "scratch/hold_space.json", encoding="utf-8"))["scenes"]
target_root = ROOT / f"sp_{arm}_clip_interim"
for scene in hold:
    path = target_root / scene / "output.json"
    if not path.is_file():
        source = W / "outputs" / f"sp_{arm}" / scene / "output.json"
        target_root.mkdir(parents=True, exist_ok=True)
        (target_root / scene).mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    for entry in payload.get("instances", {}).values():
        if not str(entry.get("naming", "")).strip():
            entry["naming"] = "clip" if entry.get("rescue_blob") is not None else "fused"
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
print("tagged", arm, "scenes", len(hold))
PY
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
echo ARM_RENAME_DONE

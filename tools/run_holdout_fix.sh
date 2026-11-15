#!/bin/bash
# Interim CLIP baseline that does not need the GPU.
#
# The 2026-11-15 split audit found that split71 (dev70/hold70) and split_space
# (dev_space/hold_space) are different splits: dev70 overlaps hold_space on 19 of
# 23 scenes, and the old 26-scene set (scenes_small) overlaps hold_space on 8.
# The final C arms used hold_space for predictions but thresholds selected on
# dev70, so the old 19/21 is contaminated.  This script only builds the *base*
# under CLIP naming, on the correct split, and reports three holdout views:
# all 23, the 8 scenes seen during 26-scene development, and the 15 unseen ones.
#
# It uses tile0.8_clip for the 26-scene set (already CLIP on GT-matched instances)
# and writes CLIP candidate names into the 44 ext scenes with naming_ext.  The
# fully deployable candidate run on the 26 scenes is left to run_baseline_fix.sh
# when the GPU is free.
set -euo pipefail
W=${W:-/mnt/data/3dgs-research/project/work/scale}
S=${S:-/mnt/data/3dgs-research/project/cloud-root/autodl-tmp/saga/data/scannet-saga}
PY=${PY:-$W/venv/bin/python}
ROOT=$W/outputs/fix-20261115
cd "$W/saga"
mkdir -p "$ROOT/evals" "$ROOT/logs"

for path in "$W/outputs/naming_ext.json" "$W/outputs/blob_scores_all.json" \
            "$W/outputs/all70" "$W/outputs/tile0.8_clip" "$W/outputs/naming_tile0.8.json" \
            "$W/scratch/hold_space.json" "$W/scratch/dev_space.json" "$W/scenes_small.json"; do
  [ -e "$path" ] || { echo "missing input: $path" >&2; exit 1; }
done

"$PY" - "$W" "$ROOT" <<'PY'
import json, os, sys
W, ROOT = sys.argv[1], sys.argv[2]
hold = json.load(open(f"{W}/scratch/hold_space.json", encoding="utf-8"))["scenes"]
dev = json.load(open(f"{W}/scratch/dev_space.json", encoding="utf-8"))["scenes"]
small = json.load(open(f"{W}/scenes_small.json", encoding="utf-8"))["scenes"]
seen = sorted(set(small) & set(hold))
unseen = sorted(set(hold) - set(small))
assert set(dev) & set(hold) == set(), "split_space dev/holdout overlap"
assert len(seen) == 8, len(seen)
assert len(unseen) == 15, len(unseen)
ext44 = sorted({row["scene"] for row in
                 json.load(open(f"{W}/outputs/naming_ext.json", encoding="utf-8"))["rows"]})
assert len(ext44) == 44, len(ext44)
for name, value in (("scenes_hold.json", hold), ("scenes_seen8.json", seen),
                    ("scenes_unseen15.json", unseen), ("scenes_ext44.json", ext44)):
    json.dump({"scenes": value}, open(f"{ROOT}/{name}", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
print(json.dumps({"hold": len(hold), "seen8": len(seen), "unseen15": len(unseen)}))
PY

# CLIP candidate names for the 44 ext scenes (the 15 unseen holdout live here).
"$PY" tools/fuse_naming.py --naming "$W/outputs/naming_ext.json" \
  --predictions "$W/outputs/all70" --scenes "$ROOT/scenes_ext44.json" \
  --xyz-root "$S" --weight 1.0 --out "$ROOT/ext44_clip" \
  >> "$ROOT/logs/fuse_ext44.log" 2>&1

"$PY" - "$ROOT" <<'PY'
import json, os, shutil, sys
from pathlib import Path
ROOT = Path(sys.argv[1])
for scene in sorted(os.listdir(ROOT / "ext44_clip")):
    path = ROOT / "ext44_clip" / scene / "output.json"
    if not path.is_file():
        continue
    payload = json.loads(path.read_text(encoding="utf-8"))
    for entry in payload.get("instances", {}).values():
        entry.setdefault("naming", "fused")
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
print("ext44 tagged")
PY

# Copy the 26-scene CLIP predictions and tag which instances carry CLIP names.
"$PY" - "$W" "$ROOT" <<'PY'
import json, os, shutil, sys
from pathlib import Path
W, ROOT = Path(sys.argv[1]), Path(sys.argv[2])
rows = json.load(open(W / "outputs/naming_tile0.8.json", encoding="utf-8"))["rows"]
by_scene = {}
for row in rows:
    by_scene.setdefault(row["scene"], {})[int(row["instance"])] = row
small = json.load(open(W / "scenes_small.json", encoding="utf-8"))["scenes"]
out = ROOT / "small26_clip"
if out.exists():
    shutil.rmtree(out)
out.mkdir(parents=True)
for scene in small:
    source = W / "outputs/tile0.8_clip" / scene / "output.json"
    if not source.is_file():
        raise SystemExit(f"missing {source}")
    payload = json.loads(source.read_text(encoding="utf-8"))
    tagged = 0
    for key, entry in payload.get("instances", {}).items():
        if int(key) in by_scene.get(scene, {}):
            entry["naming"] = "clip"
            tagged += 1
        else:
            entry["naming"] = "fused"
    target = out / scene
    target.mkdir(parents=True)
    (target / "output.json").write_text(json.dumps(payload, ensure_ascii=False),
                                         encoding="utf-8")
    print(f"{scene}: {tagged} clip-tagged", flush=True)
PY

# Assemble the 70-scene interim directory and its manifest.
"$PY" - "$W" "$ROOT" <<'PY'
import json, os, shutil, sys
from datetime import datetime
from pathlib import Path
W, ROOT = Path(sys.argv[1]), Path(sys.argv[2])
small = json.load(open(W / "scenes_small.json", encoding="utf-8"))["scenes"]
out = ROOT / "all70_clip_interim"
if out.exists():
    shutil.rmtree(out)
out.mkdir(parents=True)
manifest = {"created": datetime.now().astimezone().isoformat(timespec="seconds"),
            "naming": {"small26": "tile0.8_clip + naming_tile0.8 (GT-selected)",
                       "ext44": "naming_ext (candidate)"},
            "scenes": {}}
for scene in sorted(os.listdir(W / "outputs/all70")):
    source = ROOT / "small26_clip" / scene if scene in set(small) else ROOT / "ext44_clip" / scene
    assert (source / "output.json").is_file(), f"{scene}: {source}"
    os.symlink(source.resolve(), out / scene)
    manifest["scenes"][scene] = str(source)
(out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2),
                                   encoding="utf-8")
print(json.dumps({"all70_clip_interim": len(manifest["scenes"])}))
PY

"$PY" tools/check_predictions.py --predictions "$ROOT/all70_clip_interim" \
  --scenes "$ROOT/scenes_hold.json" --base "$W/outputs/all70" --require-naming \
  --output "$ROOT/evals/check_base_clip.json"

# Merge naming for the holdout AP: 26-scene CLIP rows + ext44 candidate rows.
"$PY" - "$W" "$ROOT" <<'PY'
import json, sys
W, ROOT = sys.argv[1], sys.argv[2]
hold = set(json.load(open(f"{ROOT}/scenes_hold.json", encoding="utf-8"))["scenes"])
rows = []
for path in (f"{W}/outputs/naming_tile0.8.json", f"{W}/outputs/naming_ext.json"):
    rows += [row for row in json.load(open(path, encoding="utf-8"))["rows"]
             if row["scene"] in hold]
json.dump({"rows": rows, "n": len(rows), "mode": "mixed",
           "meta": {"merged_for": "hold23 interim"}},
          open(f"{ROOT}/naming_hold_interim.json", "w", encoding="utf-8"),
          ensure_ascii=False)
print(json.dumps({"hold_naming_rows": len(rows)}))
PY

for listname in hold seen8 unseen15; do
  "$PY" tools/target_eval.py --predictions "$ROOT/all70_clip_interim" \
    --gt "$W/outputs/gt" --saga-root "$S" --scenes "$ROOT/scenes_${listname}.json" \
    --formation --class-aware --output "$ROOT/evals/eval_base_clip_${listname}.json"
  "$PY" tools/ap_eval.py --predictions "$ROOT/all70_clip_interim" \
    --scenes "$ROOT/scenes_${listname}.json" --xyz-root "$S" \
    --naming "$ROOT/naming_hold_interim.json" --confidence margin \
    --missing-confidence support --output "$ROOT/evals/apfix_base_clip_${listname}.json"
done

# Copy the all-23 result to the name summarize_baseline.py expects.
cp "$ROOT/evals/eval_base_clip_hold.json" "$ROOT/evals/eval_sp_base_clip.json"
cp "$ROOT/evals/apfix_base_clip_hold.json" "$ROOT/evals/apfix_base_clip.json"
"$PY" tools/summarize_baseline.py --root "$ROOT" \
  --output "$ROOT/evals/baseline_summary.json"
echo INTERIM_BASELINE_DONE

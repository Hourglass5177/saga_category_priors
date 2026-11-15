#!/bin/bash
# P1 large-object guardrail on the correct split.
#
# 0.8 m base: all70_clip (full if the queued run finished, else interim).
# 1.5 m base: the 8 seen holdout scenes already have tile_amg_a0 predictions;
# the 15 unseen scenes are clustered here at 1.5 m on scroot_ext.
# target_eval is run WITHOUT --class-aware: hit/recall/precision are
# class-agnostic, so the fused/semantic 1.5 m names do not contaminate them.
set -euo pipefail
W=${W:-/mnt/data/3dgs-research/project/work/scale}
S=${S:-/mnt/data/3dgs-research/project/cloud-root/autodl-tmp/saga/data/scannet-saga}
PY=${PY:-$W/venv/bin/python}
ROOT=${ROOT:-$W/outputs/fix-20261115-p1}
BASE08=${BASE08:-$W/outputs/fix-20261115-full/all70_clip}
[ -d "$BASE08" ] || BASE08=$W/outputs/fix-20261115/all70_clip_interim
cd "$W/saga"
mkdir -p "$ROOT/evals" "$ROOT/logs"

"$PY" - "$W" "$ROOT" <<'PY'
import json, sys
W, ROOT = sys.argv[1], sys.argv[2]
hold = json.load(open(f"{W}/scratch/hold_space.json", encoding="utf-8"))["scenes"]
small = json.load(open(f"{W}/scenes_small.json", encoding="utf-8"))["scenes"]
seen = sorted(set(small) & set(hold))
unseen = sorted(set(hold) - set(small))
json.dump({"scenes": hold}, open(f"{ROOT}/scenes_hold.json", "w", encoding="utf-8"))
json.dump({"scenes": unseen}, open(f"{ROOT}/scenes_unseen15.json", "w", encoding="utf-8"))
json.dump({"scenes": seen}, open(f"{ROOT}/scenes_seen8.json", "w", encoding="utf-8"))
print(len(hold), len(seen), len(unseen))
PY

# 1.5 m clustering for the 15 unseen holdout scenes.
for scene in $(python3 -c "import json;print(' '.join(json.load(open('$ROOT/scenes_unseen15.json'))['scenes']))"); do
  [ -f "$ROOT/large15_1.5/$scene/output.json" ] && continue
  "$PY" tools/scale_adaptive_cluster.py --saga-root "$W/scroot_ext" --scene "$scene" \
    --mode a0 --label-features "$W/label_features.npy" --tile-size 1.5 \
    --tile-sample 2000 --tile-halo 0.6 --out "$ROOT/large15_1.5/$scene" \
    >> "$ROOT/logs/large15.log" 2>&1
  echo "done $scene"
done

# Assemble hold23 at 1.5 m: 8 seen from tile_amg_a0 + 15 new.
"$PY" - "$W" "$ROOT" <<'PY'
import json, os, shutil, sys
from pathlib import Path
W, ROOT = Path(sys.argv[1]), Path(sys.argv[2])
hold = json.load(open(ROOT / "scenes_hold.json", encoding="utf-8"))["scenes"]
seen = set(json.load(open(ROOT / "scenes_seen8.json", encoding="utf-8"))["scenes"])
out = ROOT / "hold23_1.5"
if out.exists():
    shutil.rmtree(out)
out.mkdir(parents=True)
manifest = {"scenes": {}}
for scene in hold:
    source = (W / "outputs/tile_amg_a0" / scene if scene in seen
              else ROOT / "large15_1.5" / scene)
    assert (source / "output.json").is_file(), f"{scene}: {source}"
    os.symlink(source.resolve(), out / scene)
    manifest["scenes"][scene] = str(source)
(out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2),
                                   encoding="utf-8")
print("hold23_1.5", len(manifest["scenes"]))
PY

for tag in hold unseen15 seen8; do
  "$PY" tools/target_eval.py --predictions "$BASE08" --gt "$W/outputs/gt" \
    --saga-root "$S" --scenes "$ROOT/scenes_${tag}.json" --formation \
    --output "$ROOT/evals/eval_large08_${tag}.json"
  "$PY" tools/target_eval.py --predictions "$ROOT/hold23_1.5" --gt "$W/outputs/gt" \
    --saga-root "$S" --scenes "$ROOT/scenes_${tag}.json" --formation \
    --output "$ROOT/evals/eval_large15_${tag}.json"
done

"$PY" - "$ROOT" <<'PY'
import json, sys
from pathlib import Path
ROOT = Path(sys.argv[1])
summary = {}
for name in ("hold", "unseen15", "seen8"):
    summary[name] = {}
    for arm in ("08", "15"):
        data = json.loads((ROOT / "evals" / f"eval_large{arm}_{name}.json").read_text())
        buckets = data["buckets"]
        summary[name][arm] = {
            "strict": data["overall"].get("strict_hit"),
            "precision": data["overall"].get("precision"),
            "buckets": {key: {"gt": value["gt"], "hit": value["hit"],
                              "missed": value["missed"], "recall": value["recall"]}
                        for key, value in buckets.items()},
        }
(ROOT / "evals" / "large_guardrail_summary.json").write_text(
    json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
for name, arms in summary.items():
    print("==", name)
    for arm, values in arms.items():
        big = values["buckets"][">=5000"]
        print(f"  {arm}: precision {values['precision']:.4f} "
              f"large {big['hit']}/{big['gt']} recall {big['recall']:.4f}")
PY
echo LARGE_GUARDRAIL_DONE

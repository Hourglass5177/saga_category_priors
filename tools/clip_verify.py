"""Re-check low-score instances with CLIP and drop or down-weight the ones it rejects (CPU).

Input: a prediction directory and the ``tools/clip_name.py --mode candidate --max-score S
--other-class`` result on it (CLIP ViT-B/32 on photo crops of every instance scoring below
``S``, classes = SAGA20 + a generic "object"). Pre-registered rule (plan v4, step 4):

* drop the instance if CLIP's top-1 is not its class and CLIP's probability of its class
  is below ``--drop-below`` (default 0.1 = twice the uniform 1/20);
* otherwise multiply its score by ``p(class) / max_k p(k)`` (1 when CLIP agrees).

Instances without a CLIP row (no usable view) are kept unchanged. Instances at or above
``S`` are never touched, so the exported high-confidence part stays identical.

    python tools/clip_verify.py --predictions <merged> --clip clip.json --scenes s.json \
        --output-root <verified>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def verify_scene(output: dict, rows: list[dict], drop_below: float) -> tuple[dict, list[dict]]:
    labels = np.asarray(output["point_labels"], dtype=np.int64)
    instances = dict(output["instances"])
    records = []
    for row in rows:
        key = str(row["instance"])
        if key not in instances or not row.get("probs"):
            continue
        classes = row["classes"]
        name = str(instances[key]["class"]).lower()
        if name not in classes:
            continue
        probs = np.asarray(row["probs"], dtype=np.float64)
        p = float(probs[classes.index(name)])
        top1 = classes[int(np.argmax(probs))]
        record = {"instance": int(key), "class": name, "top1": top1, "p": round(p, 4),
                  "score": float(instances[key]["score"])}
        if top1 != name and p < drop_below:
            record["action"] = "drop"
            labels[labels == int(key)] = -1
            del instances[key]
        else:
            factor = p / float(probs.max())
            record["action"] = "scale"
            record["factor"] = round(factor, 4)
            entry = dict(instances[key])
            entry["score"] = float(entry["score"]) * factor
            instances[key] = entry
        records.append(record)
    result = dict(output)
    result["point_labels"] = labels.tolist()
    result["instances"] = instances
    return result, records


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--clip", type=Path, required=True)
    parser.add_argument("--scenes", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--drop-below", type=float, default=0.1)
    args = parser.parse_args()

    clip = json.loads(args.clip.read_text(encoding="utf-8"))
    by_scene: dict[str, list[dict]] = {}
    for row in clip["rows"]:
        by_scene.setdefault(row["scene"], []).append(row)
    scenes = json.loads(args.scenes.read_text(encoding="utf-8"))["scenes"]
    summary = {"options": {k: str(v) for k, v in vars(args).items()}, "scenes": {}}
    for scene in scenes:
        source = args.predictions / scene / "output.json"
        if not source.is_file():
            continue
        output = json.loads(source.read_text(encoding="utf-8"))
        verified, records = verify_scene(output, by_scene.get(scene, []), args.drop_below)
        target = args.output_root / scene / "output.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(verified), encoding="utf-8")
        summary["scenes"][scene] = {"checked": len(records),
                                    "dropped": sum(r["action"] == "drop" for r in records),
                                    "records": records}
        print(f"{scene}: checked {len(records)}, dropped "
              f"{summary['scenes'][scene]['dropped']}", flush=True)
    (args.output_root / "clip_verify_summary.json").write_text(json.dumps(summary, indent=1),
                                                              encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

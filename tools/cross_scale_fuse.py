"""Fuse a fine-scale segmentation with a coarse-scale one.

Fine tiles find small objects but chop big ones into pieces; coarse tiles keep objects whole
but miss the small ones. Each has what the other lacks, so instead of picking one, a fine
instance is kept only when it is *not* swallowed by a coarse instance:

* a fine piece lying >= ``--contain`` inside one coarse instance is a fragment of that
  object, and is dropped;
* a fine piece that sticks out of every coarse instance is a real object the coarse pass
  missed, and is written on top.

That is the whole rule -- no model, no training, and every number stays comparable to the
single-scale runs because the output format is unchanged.

    python tools/cross_scale_fuse.py --fine ../outputs/merged_a0 --coarse ../outputs/tile3.5_amg \
        --scenes ../scratch/scenes6f.json --output ../outputs/fused_scale
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def instances_of(prediction: np.ndarray) -> dict[int, np.ndarray]:
    ids = np.unique(prediction[prediction >= 0])
    return {int(value): np.flatnonzero(prediction == value) for value in ids}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fine", type=Path, required=True)
    parser.add_argument("--coarse", type=Path, required=True)
    parser.add_argument("--scenes", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--contain", type=float, default=0.8,
                        help="share of a fine instance inside one coarse instance that makes it a fragment")
    parser.add_argument("--max-fine-size", type=int, default=5000,
                        help="only fine instances up to this size are candidates; coarse keeps the big ones")
    parser.add_argument("--min-stick", type=int, default=30,
                        help="fine instances need this many own Gaussians outside to survive")
    args = parser.parse_args()

    scenes = json.loads(args.scenes.read_text(encoding="utf-8"))["scenes"]
    kept = dropped = 0
    for scene in scenes:
        fine_payload = json.loads((args.fine / scene / "output.json").read_text())
        coarse_payload = json.loads((args.coarse / scene / "output.json").read_text())
        fine = np.asarray(fine_payload["point_labels"], dtype=np.int64)
        coarse = np.asarray(coarse_payload["point_labels"], dtype=np.int64)
        fine_sets = instances_of(fine)
        coarse_sets = instances_of(coarse)

        # start from the coarse partition: it keeps big objects in one piece
        labels = coarse.copy()
        owner = {int(value): index for index, value in enumerate(sorted(coarse_sets))}
        next_id = len(owner)
        instances = {str(index): coarse_payload["instances"].get(str(value), {})
                     for value, index in owner.items()}

        for fine_id, members in fine_sets.items():
            inside = np.zeros(len(members), dtype=bool)
            best_coarse, best_share = None, 0.0
            for coarse_id, coarse_members in coarse_sets.items():
                shared = int(np.count_nonzero(coarse[members] == coarse_id))
                if shared > best_share:
                    best_coarse, best_share = coarse_id, shared / len(members)
            if len(members) > args.max_fine_size:
                dropped += 1
                continue
            if best_coarse is not None and best_share >= args.contain:
                dropped += 1
                continue
            outside = members[coarse[members] < 0]
            if len(outside) < args.min_stick:
                dropped += 1
                continue
            labels[outside] = next_id
            instances[str(next_id)] = fine_payload["instances"].get(str(fine_id), {})
            next_id += 1
            kept += 1

        payload = json.loads((args.coarse / scene / "output.json").read_text())
        payload["point_labels"] = labels.tolist()
        payload["instances"] = instances
        payload["cross_scale"] = {"fine_kept": kept, "fine_dropped": dropped,
                                  "contain": args.contain}
        (args.output / scene).mkdir(parents=True, exist_ok=True)
        (args.output / scene / "output.json").write_text(json.dumps(payload), encoding="utf-8")
        print(f"{scene}: 保留细尺度 {kept}，丢弃 {dropped}", flush=True)
    print(json.dumps({"kept": kept, "dropped": dropped}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

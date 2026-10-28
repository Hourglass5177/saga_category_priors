"""Necessary-condition check: does a scene even contain 2D masks of a class?

Before building any mask-driven recovery we need to know whether the existing
GroundingDINO+SAM output covers the classes of the instances that the 3D
pipeline loses. This is a cheap upper bound: a class with zero masks in a scene
cannot be recovered from those masks, whatever the lifting does.

    python tools/mask_inventory.py --scenes configs/baseline/phase1-scenes.json \
        --saga-root /root/autodl-tmp/saga/data/scannet-saga \
        --trace /root/autodl-tmp/outputs/b0-20261029/trace-instances.csv \
        --output /root/autodl-tmp/outputs/mask-inventory.json
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from postprocess import DEFAULT_CLASSES  # noqa: E402

LOW_SUPPORT = 1500


def scene_masks(scene_root: Path) -> dict[str, dict]:
    """Class name -> mask count, area statistics, over all frames of a scene."""
    frames = sorted((scene_root / "saga/labels").glob("*.pt"))
    table: dict[str, dict] = defaultdict(lambda: {"masks": 0, "frames": 0, "areas": []})
    for frame in frames:
        labels = torch.load(frame, map_location="cpu", weights_only=False)
        masks_path = scene_root / "saga/masks" / frame.name
        if not masks_path.is_file():
            continue
        masks = torch.load(masks_path, map_location="cpu", weights_only=False)
        seen = set()
        for index, mask in enumerate(masks):
            if index >= len(labels):
                break
            name = DEFAULT_CLASSES[int(labels[index])]
            area = int(mask.sum())
            entry = table[name]
            entry["masks"] += 1
            entry["areas"].append(area)
            seen.add(name)
        for name in seen:
            table[name]["frames"] += 1
    for name, entry in table.items():
        areas = sorted(entry.pop("areas"))
        entry["median_area"] = areas[len(areas) // 2] if areas else 0
        entry["max_area"] = areas[-1] if areas else 0
    return dict(table)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scenes", type=Path, required=True)
    parser.add_argument("--saga-root", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    taxonomy = json.loads((ROOT / "category_priors/default_taxonomy.json").read_text(encoding="utf-8"))
    canonical = [c.lower() for c in taxonomy["canonical_classes"]]
    scenes = json.loads(args.scenes.read_text(encoding="utf-8"))["scenes"]
    rows = list(csv.DictReader(args.trace.open(encoding="utf-8")))
    for row in rows:
        index = int(row["category"])
        row["class_name"] = canonical[index] if 0 <= index < len(canonical) else None

    inventory, coverage = {}, []
    for index, scene in enumerate(scenes, 1):
        table = scene_masks(args.saga_root / scene)
        inventory[scene] = table
        for row in rows:
            if row["scene"] != scene or not row["class_name"]:
                continue
            if int(row["gaussians"]) >= LOW_SUPPORT:
                continue
            entry = table.get(row["class_name"], {})
            coverage.append(dict(scene=scene, instance=int(row["instance"]),
                                 category=row["class_name"],
                                 gaussians=int(row["gaussians"]),
                                 masks=entry.get("masks", 0),
                                 frames=entry.get("frames", 0),
                                 median_area=entry.get("median_area", 0),
                                 death=row["death"]))
        print(f"[{index}/{len(scenes)}] {scene}: {len(table)} classes with masks", flush=True)

    total = len(coverage)
    covered = sum(1 for c in coverage if c["masks"] > 0)
    multi = sum(1 for c in coverage if c["frames"] >= 2)
    payload = {"low_support_threshold": LOW_SUPPORT,
               "low_support_instances": total,
               "with_any_mask_of_class": covered,
               "with_masks_in_two_or_more_frames": multi,
               "instances": coverage,
               "inventory": inventory}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"low-support SAGA20 instances: {total}")
    print(f"  class present in >=1 mask: {covered}")
    print(f"  masks in >=2 frames:       {multi}")
    print("  by class:", dict(Counter(c["category"] for c in coverage).most_common()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

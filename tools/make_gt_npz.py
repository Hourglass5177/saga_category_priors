"""Build one ground-truth npz per ScanNet scene in the reconstruction frame.

The official evaluator in ``category_priors/evaluator.py`` expects
``coords/semantic/instance`` where ``semantic`` indexes the taxonomy's canonical
class list. The raw mesh lives in the original ScanNet frame, so the scene's own
``axis_alignment`` is applied first; with ``gaussian_to_gt_transform`` identity
the Gaussians then map into this frame directly.

    python tools/make_gt_npz.py --scenes configs/baseline/phase1-scenes.json \
        --saga-root /root/autodl-tmp/saga/data/scannet-saga \
        --scannet-minimal /root/autodl-tmp/saga/data/scannet-minimal \
        --output /root/autodl-tmp/outputs/b0-20261029/gt
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from long_tail_stats import (  # noqa: E402
    apply_transform, gt_frame_transform, read_groups, read_ply_xyz, read_segments,
    vertex_instances,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from category_priors.taxonomy import load_taxonomy  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scenes", type=Path, required=True)
    parser.add_argument("--saga-root", type=Path, required=True)
    parser.add_argument("--scannet-minimal", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--taxonomy", type=Path)
    args = parser.parse_args()

    taxonomy = load_taxonomy(args.taxonomy)
    canonical = {name: index for index, name in enumerate(taxonomy.canonical_classes)}
    scenes = json.loads(args.scenes.read_text(encoding="utf-8"))["scenes"]
    args.output.mkdir(parents=True, exist_ok=True)
    written, unmapped = [], set()
    for index, scene in enumerate(scenes, 1):
        scan = args.scannet_minimal / "scans" / scene
        groups = read_groups(scan / f"{scene}.aggregation.json")
        segments = read_segments(scan / f"{scene}_vh_clean_2.0.010000.segs.json")
        instance, meta = vertex_instances(groups, segments)
        coords = read_ply_xyz(scan / f"{scene}_vh_clean_2.ply")
        if len(coords) != len(instance):
            raise ValueError(f"{scene}: mesh/segmentation length mismatch")
        coords = apply_transform(coords, gt_frame_transform(args.saga_root / scene))

        semantic = np.full(len(instance), -1, dtype=np.int64)
        for value, row in meta.items():
            class_name = taxonomy.map_label("scannet200", row["raw_label"])
            if class_name is None:
                unmapped.add(row["raw_label"])
                continue
            semantic[instance == value] = canonical[class_name]
        path = args.output / f"{scene}.npz"
        np.savez_compressed(path, coords=coords.astype(np.float64),
                            semantic=semantic, instance=instance.astype(np.int64))
        written.append(scene)
        print(f"[{index}/{len(scenes)}] {scene}: {len(coords)} vertices, "
              f"{len(meta)} instances, {int((semantic >= 0).sum())} labelled", flush=True)

    summary = {"scenes": written, "count": len(written),
               "unmapped_raw_labels": sorted(unmapped)}
    (args.output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {len(written)} scenes; unmapped raw labels: {len(unmapped)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

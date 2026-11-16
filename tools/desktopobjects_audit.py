"""Audit the six DesktopObjects-360 desks and their 3D instance labels.

The release ships a 3DGS/2DGS point cloud whose ``inst_label`` vertex property is
the 3D instance id, plus ``class.txt`` and per-image 2D masks.  No model or GT is
invented here; this tool only records what is present so the Table subset has a
manifest.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

DEFAULT_ROOT = Path("/mnt/data/3dgs-research/project/work/scale/data/desktopobjects360")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    from plyfile import PlyData

    desks = []
    for desk in sorted(args.root.glob("Desk*")):
        if not desk.is_dir():
            continue
        class_file = desk / "class.txt"
        candidates = sorted(desk.rglob("point_cloud/iteration_30000/point_cloud.ply"))
        ply = candidates[0] if candidates else desk / "missing.ply"
        if not (class_file.is_file() and ply.is_file()):
            continue
        names = {}
        for line in class_file.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) >= 2:
                names[int(parts[-1])] = " ".join(parts[:-1])
        vertex = PlyData.read(str(ply))["vertex"]
        xyz = np.stack([np.asarray(vertex[axis], dtype=np.float64) for axis in ("x", "y", "z")], axis=1)
        labels = np.asarray(vertex["inst_label"], dtype=np.int64)
        objects = []
        for instance in sorted(int(v) for v in np.unique(labels) if int(v) > 0):
            points = xyz[labels == instance]
            extent = points.max(axis=0) - points.min(axis=0)
            objects.append({"instance": instance,
                            "class": names.get(instance, "unknown"),
                            "support": int(len(points)),
                            "extent_m": [round(float(v), 4) for v in extent],
                            "diagonal_m": round(float(np.linalg.norm(extent)), 4)})
        masks = list((desk / "mask").glob("*.png"))
        images = list((desk / "images").glob("*.jpg"))
        desks.append({"desk": desk.name, "objects": objects, "object_count": len(objects),
                      "gaussians": int(len(labels)), "masks": len(masks), "images": len(images),
                      "ply": str(ply), "class_file": str(class_file)})
    payload = {"version": "tail3dgs-table-v1", "source": "DesktopObjects-360",
               "license": "CC BY 4.0", "desks": desks,
               "totals": {"desks": len(desks),
                          "objects": int(sum(d["object_count"] for d in desks)),
                          "gaussians": int(sum(d["gaussians"] for d in desks))}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload["totals"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

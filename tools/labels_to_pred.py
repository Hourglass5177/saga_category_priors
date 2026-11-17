#!/usr/bin/env python3
"""Convert an OpenSplat3D clustering/labels.npy to the SAGA output.json contract."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
from plyfile import PlyData


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--labels", type=Path, required=True)
    p.add_argument("--ply", type=Path, required=True)
    p.add_argument("--pred", type=Path, required=True)
    p.add_argument("--scene", default="8e6ff28354")
    args = p.parse_args()
    values = np.load(args.labels).astype(np.int64).reshape(-1)
    n = len(PlyData.read(str(args.ply))["vertex"])
    if len(values) != n:
        raise SystemExit(f"labels {len(values)} != PLY {n}")
    out = args.pred / args.scene
    out.mkdir(parents=True, exist_ok=True)
    (out / "output.json").write_text(json.dumps({"scene": args.scene, "point_labels": values.tolist()}), encoding="utf-8")
    print(json.dumps({"labels": len(values), "pred": str(out)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

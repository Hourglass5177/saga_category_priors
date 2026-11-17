#!/usr/bin/env python3
"""Run OpenSplat3D on the existing 8e6 SAGA 3DGS scene.

This is a controlled external-formation comparison:
- geometry is frozen to the existing 8e6 3DGS PLY;
- only OpenSplat3D instance features are trained;
- SAM masks are produced by the official OpenSplat3D extractor;
- the output labels are converted to the SAGA evaluation contract.

No GT is read before eval.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

W = Path("/mnt/data/3dgs-research/project/work/scale")
OS3D = W / "third_party/opensplat3d"
VENV = W / "os3d-venv/bin/python"
DATA = W / "outputs/os3d-20261118/data/8e6"
RUN = W / "outputs/os3d-20261118/runs/8e6"
PRED = W / "outputs/benchmark/preds/os3d_8e6"
GT = W / "outputs/benchmark/gt_raw"
SAGA_SCENE = W / "outputs/scannetpp/prepared_small/scenes/8e6ff28354"
CONFIG = Path(__file__).resolve().parents[1] / "configs/opensplat3d/8e6.yaml"
LOGS = W / "logs"


def env() -> dict[str, str]:
    import os
    result = os.environ.copy()
    result["PYTHONPATH"] = ":".join(str(p) for p in (
        OS3D, OS3D / "submodules/diff-gaussian-rasterization", OS3D / "submodules/simple-knn",
    ))
    result["CUDA_HOME"] = "/usr"
    result["TORCH_CUDA_ARCH_LIST"] = "8.9"
    return result


def run(command: list[str], log: Path) -> None:
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8") as stream:
        stream.write("$ " + " ".join(command) + "\n")
        stream.flush()
        result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, env=env())
    if result.returncode:
        raise SystemExit(f"command failed ({result.returncode}); see {log}")


def prepare() -> None:
    if not (DATA / "images").exists() or not (DATA / "sparse/0/points3D.ply").is_file():
        raise SystemExit(f"missing 8e6 data links in {DATA}")
    count = len(list((DATA / "images").glob("*.jpg")))
    if count != 120:
        raise SystemExit(f"expected 120 images, got {count}")
    print(json.dumps({"data": str(DATA), "images": count, "masks": len(list((DATA / "sam").glob("*.npz")))}))


def masks() -> None:
    sam = DATA / "sam"
    if len(list(sam.glob("*.npz"))) >= 100:
        print(json.dumps({"masks": len(list(sam.glob("*.npz"))), "skipped": True}))
        return
    run([str(VENV), str(OS3D / "opensplat3d/masks/extract_sam_masks.py"), str(DATA),
         "--img-subdir", "images", "--output-subdir", "sam", "--sort", "score", "--compress"],
        LOGS / "os3d_sam_8e6.log")
    print(json.dumps({"masks": len(list(sam.glob("*.npz")))}))


def train() -> None:
    run([str(VENV), str(OS3D / "opensplat3d/train.py"), "--config", str(CONFIG), "--seed", "0"],
        LOGS / "os3d_train_8e6.log")
    print(json.dumps({"runs": [str(p) for p in RUN.glob("*") if p.is_dir()]}))


def latest_model() -> Path:
    candidates = sorted(
        (p for p in RUN.rglob("clustering/labels.npy")),
        key=lambda p: p.stat().st_mtime,
    )
    if not candidates:
        raise SystemExit(f"no OpenSplat3D clustering/labels.npy below {RUN}")
    return candidates[-1].parent.parent


def labels() -> None:
    import numpy as np
    model = latest_model()
    path = model / "clustering/labels.npy"
    values = np.load(path).astype(np.int64).reshape(-1)
    import json as _json
    ply = SAGA_SCENE / "output_models/point_cloud/iteration_30000/scene_point_cloud.ply"
    from plyfile import PlyData
    n = len(PlyData.read(str(ply))["vertex"])
    if len(values) != n:
        raise SystemExit(f"labels {len(values)} != PLY {n}")
    PRED.mkdir(parents=True, exist_ok=True)
    out = PRED / "8e6ff28354"
    out.mkdir(parents=True, exist_ok=True)
    (out / "output.json").write_text(_json.dumps({"scene": "8e6ff28354", "point_labels": values.tolist()}),
                                     encoding="utf-8")
    print(_json.dumps({"model": str(model), "labels": len(values), "pred": str(out)}))


def evaluate() -> None:
    run([str(W / "venv/bin/python"), str(Path(__file__).resolve().parents[1] / "tools/scannetpp_eval.py"),
         "--gt", str(GT), "--predictions", str(PRED), "--scene", "8e6ff28354",
         "--saga-root", str(SAGA_SCENE.parent), "--output", str(W / "outputs/os3d-20261118/eval_os3d_8e6.json")],
        LOGS / "os3d_eval_8e6.log")


def compare() -> None:
    a0 = json.loads((W / "outputs/benchmark/eval_8e6_a0.json").read_text(encoding="utf-8"))
    os3d = json.loads((W / "outputs/os3d-20261118/eval_os3d_8e6.json").read_text(encoding="utf-8"))
    payload = {"scene": "8e6ff28354", "a0": a0["total"], "os3d": os3d["total"],
               "a0_mapped": a0["mapped_fraction"], "os3d_mapped": os3d["mapped_fraction"],
               "gate": ">=6/11 absorbed targets IoU>=0.25"}
    (W / "outputs/os3d-20261118/compare_a0_os3d.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("prepare", "masks", "train", "labels", "eval", "compare", "all"),
                        default="all")
    args = parser.parse_args()
    if args.stage in ("prepare", "all"):
        prepare()
    if args.stage in ("masks", "all"):
        masks()
    if args.stage in ("train", "all"):
        train()
    if args.stage in ("labels", "all"):
        labels()
    if args.stage in ("eval", "all"):
        evaluate()
    if args.stage in ("compare", "all"):
        compare()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

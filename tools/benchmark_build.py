"""Resumable builder for one Tail3DGS scene.

Stages mirror the commands in docs/ScanNet++接入.md and only call the existing
teacher pipeline.  Paths live under outputs/benchmark by default.

    python tools/benchmark_build.py --sid 4e0b8cbd33 --stage all
    python tools/benchmark_build.py --sid 4e0b8cbd33 --stage amg
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_W = Path("/mnt/data/3dgs-research/project/work/scale")
DEFAULT_RAW = Path("/mnt/3dgs-archive/scannetpp_raw")
STAGES = ("prepare", "train", "amg", "scale", "features", "gt", "eval")


def run(command: list[str], log: Path) -> None:
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8") as stream:
        stream.write("$ " + " ".join(command) + "\n")
        stream.flush()
        result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode:
        raise SystemExit(f"command failed ({result.returncode}): {' '.join(command)}")


def paths(args):
    prepared = args.root / "prepared" / "scenes" / "scenes" / args.sid
    model = args.root / "models" / args.sid
    masks = prepared / "saga" / "masks"
    scales = prepared / "saga" / "mask_scales"
    features = prepared / "saga" / "contrastive_feature_point_cloud.ply"
    gate = prepared / "saga" / "scale_gate.pt"
    gt = args.root / "gt_raw"
    return prepared, model, masks, scales, features, gate, gt


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sid", required=True)
    parser.add_argument("--stage", choices=(*STAGES, "all"), default="all")
    parser.add_argument("--root", type=Path, default=DEFAULT_W / "outputs" / "benchmark")
    parser.add_argument("--raw-root", type=Path, default=DEFAULT_RAW)
    parser.add_argument("--python", default=str(DEFAULT_W / "env-saga/bin/python"))
    parser.add_argument("--venv-python", default=str(DEFAULT_W / "venv/bin/python"))
    parser.add_argument("--frames", type=int, default=120)
    args = parser.parse_args()

    prepared, model, masks, scales, features, gate, gt = paths(args)
    logs = args.root / "logs"
    wanted = STAGES if args.stage == "all" else (args.stage,)
    if "prepare" in wanted and not (prepared / "fastRecon/dense/sparse/0/cameras.txt").is_file():
        run([args.python, str(ROOT / "tools/scannetpp_scene_prep.py"), "--sid", args.sid,
             "--raw-root", str(args.raw_root), "--max-frames", str(args.frames),
             "--output", str(args.root / "prepared" / "scenes")], logs / f"{args.sid}-prepare.log")
    if "train" in wanted and not (model / "point_cloud/iteration_15000/scene_point_cloud.ply").is_file():
        prepared.mkdir(parents=True, exist_ok=True)
        run([args.python, str(ROOT / "train_scene.py"), "-s", str(prepared), "-m", str(model),
             "-r", "2", "--iterations", "15000", "--densify_until_iter", "3000",
             "--sparse_path", str(prepared / "fastRecon/dense/sparse/0"),
             "--images_path", str(prepared / "fastRecon/dense/sparse/0/images")],
            logs / f"{args.sid}-3dgs.log")
    ply = model / "point_cloud/iteration_15000/scene_point_cloud.ply"
    if ply.is_file():
        target = prepared / "output_models/point_cloud/iteration_30000/scene_point_cloud.ply"
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.is_symlink() or target.resolve() != ply.resolve():
            target.unlink(missing_ok=True)
            target.symlink_to(ply)
        cfg = prepared / "output_models/cfg_args"
        if not cfg.is_symlink() and not cfg.exists():
            cfg.symlink_to(model / "cfg_args")
    if "amg" in wanted and not any(masks.glob("frame_*.pt")):
        masks.mkdir(parents=True, exist_ok=True)
        run([args.python, str(ROOT / "tools/run_amg.py"), "--scene-root", str(prepared),
             "--output-dir", str(masks), "--frames", str(args.frames), "--points-per-side", "32"],
            logs / f"{args.sid}-amg.log")
    if "scale" in wanted and not any(scales.glob("frame_*.pt")):
        scales.mkdir(parents=True, exist_ok=True)
        run([args.python, str(ROOT / "get_scale.py"), "--sh_degree", "0",
             "--masks_path", str(masks), "--point_cloud_path", str(ply),
             "--sparse_path", str(prepared / "fastRecon/dense/sparse/0"),
             "--images_path", str(prepared / "fastRecon/dense/sparse/0/images"),
             "--mask_scales_path", str(scales),
             "--progress_path", str(prepared / "saga/scale_progress.jsonl")],
            logs / f"{args.sid}-scale.log")
    if "features" in wanted and not features.is_file():
        run([args.python, str(ROOT / "train_contrastive_feature.py"), "--sh_degree", "0",
             "--feature_dim", "32", "--resolution", "2",
             "--images_path", str(prepared / "fastRecon/dense/sparse/0/images"),
             "--sparse_path", str(prepared / "fastRecon/dense/sparse/0"),
             "--masks_path", str(masks), "--mask_scales_path", str(scales),
             "--point_cloud_path", str(ply),
             "--contrastive_feature_point_cloud_path", str(features),
             "--scale_gate_path", str(gate), "--iterations", "5000", "--num_sampled_rays", "200",
             "--progress_path", str(prepared / "saga/feature_progress.jsonl")],
            logs / f"{args.sid}-features.log")
    if "gt" in wanted:
        gt.mkdir(parents=True, exist_ok=True)
        run([args.venv_python, str(ROOT / "tools/scannetpp_gt.py"), "--sid", args.sid,
             "--raw-root", str(args.raw_root), "--vocab", "raw", "--output", str(gt)],
            logs / f"{args.sid}-gt.log")
    if "eval" in wanted:
        raise SystemExit("eval needs a predictions dir; run scannetpp_eval.py directly")
    print(f"{args.sid}: {args.stage} done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

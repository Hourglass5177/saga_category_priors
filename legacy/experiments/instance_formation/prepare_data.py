"""Prepare all official ScanNet training sequences with existing RGB/GS code."""
from pathlib import Path
import argparse
import json
import sys
from urllib.request import urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from category_priors.instance_formation.data import make_splits, prepare_rgbd_scene
from category_priors.scannet import read_axis_alignment
from category_priors.scannet_saga import prepare_saga_scene


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    splits = sub.add_parser("splits")
    splits.add_argument("--output", type=Path, required=True)
    splits.add_argument("--development-count", type=int, default=56)
    prepare = sub.add_parser("prepare")
    prepare.add_argument("--splits", type=Path, required=True)
    prepare.add_argument("--split", default="train", choices=("train", "development", "evaluation", "final_train"))
    prepare.add_argument("--scene-ids", nargs="*")
    prepare.add_argument("--scans-root", type=Path, required=True)
    prepare.add_argument("--sens-root", type=Path, required=True)
    prepare.add_argument("--annotation-root", type=Path, required=True)
    prepare.add_argument("--label-map", type=Path, required=True)
    prepare.add_argument("--output", type=Path, required=True)
    prepare.add_argument("--reconstruction-root", type=Path)
    prepare.add_argument("--frame-stride", type=int, default=20)
    prepare.add_argument("--max-frames", type=int)
    args = parser.parse_args()
    if args.command == "splits":
        base = "https://raw.githubusercontent.com/ScanNet/ScanNet/master/Tasks/Benchmark/"
        train, val = [urlopen(base + f"scannetv2_{s}.txt").read().decode().split() for s in ("train", "val")]
        result = make_splits(train, val, development_count=args.development_count)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print({k: len(v) for k, v in result.items() if isinstance(v, list)})
        return
    scenes = args.scene_ids or json.loads(args.splits.read_text())[args.split]
    prepared = []
    for scene in scenes:
        scan = args.scans_root / scene
        sens = args.sens_root / f"{scene}.sens"
        reconstruction = args.reconstruction_root / scene if args.reconstruction_root else None
        gaussian = (reconstruction / "output_models/point_cloud/iteration_30000/scene_point_cloud.ply"
                    if reconstruction else None)
        manifest = prepare_rgbd_scene(
            sens, args.output / scene, scene_id=scene,
            aggregation_path=scan / f"{scene}.aggregation.json", label_map_path=args.label_map,
            instance_archive=args.annotation_root / scene / f"{scene}_2d-instance-filt.zip",
            axis_alignment=read_axis_alignment(scan / f"{scene}.txt"),
            frame_stride=args.frame_stride, max_frames=args.max_frames, gaussian_ply=gaussian)
        if reconstruction:
            prepare_saga_scene(args.scans_root, scene, sens, args.reconstruction_root,
                               frame_stride=args.frame_stride, max_frames=args.max_frames)
        prepared.append(str(manifest.resolve()))
        print(scene, manifest, flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / f"{args.split}-scenes.json").write_text(json.dumps(prepared, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

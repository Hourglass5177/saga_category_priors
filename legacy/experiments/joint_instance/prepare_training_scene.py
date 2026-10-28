"""Prepare official training RGB/poses/geometry on CPU; emit, never run, GPU jobs.

The existing ScanNet preparation reads .sens, mesh XYZ/RGB and axisAlignment.
Its discovery helper checks annotation filenames exist but does not read their
contents. No instance/category annotation enters reconstruction or its argv.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shlex
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from category_priors.scannet_saga import prepare_saga_scene


SCENES = ("scene0191_00", "scene0119_00")
SOURCE = Path("/root/autodl-tmp/saga/workspace/saga")
RUNTIME = Path("/saga-runtime/joint-instance")


def prepare(args: argparse.Namespace, scene_id: str) -> dict:
    sens = args.sens_root / f"{scene_id}.sens"
    base = args.output_root.resolve() / scene_id
    manifest_path = base / "scene_preparation_manifest.json"
    # Reuse an identical preparation; changed selection must use another output
    # root so old image files cannot silently enter the new reconstruction.
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        selection = manifest["frame_selection"]
        old = (Path(manifest["source"]["sens_path"]).resolve(),
               selection["frame_stride"], selection["max_frames"])
        new = (sens.resolve(), args.frame_stride, args.max_frames)
        if old != new or manifest["initial_point_cloud"]["vertices"] > args.max_initial_points:
            raise ValueError(f"{base}: existing preparation differs; use a new --output-root")
    else:
        image_dir = base / "fastRecon/dense/sparse/0/images"
        if image_dir.is_dir() and any(image_dir.iterdir()):
            raise FileExistsError(f"Unfinished preparation at {base}; inspect before reusing it")
        manifest = prepare_saga_scene(args.dataset_root, scene_id, sens, args.output_root,
                                      frame_stride=args.frame_stride, max_frames=args.max_frames,
                                      max_initial_points=args.max_initial_points)
    sparse = base / "fastRecon/dense/sparse/0"
    images = sparse / "images"
    initial = sparse / "points3D.ply"
    required = [manifest_path, sparse / "cameras.txt", sparse / "images.txt", initial]
    required.extend(images / row["filename"] for row in manifest["frame_selection"]["frames"])
    for path in required:
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"Missing prepared input: {path}")
    model = base / "output_models"
    # run_pipeline defaults to SH degree zero and this exact scene directory
    # layout. Reconstruction itself is a separate train_scene.py entry point.
    training_args = ["--source_path", str(base), "--model_path", str(model),
        "--images_path", str(images), "--sparse_path", str(sparse),
        "--point_cloud_path", str(initial), "--sh_degree", "0",
        "--iterations", str(args.iterations),
        "--save_iterations", *[str(n) for n in sorted({min(15000, args.iterations), args.iterations})],
        "--checkpoint_iterations", *[str(n) for n in sorted(set(range(5000, args.iterations, 5000)) | {args.iterations})],
        "--resolution", str(args.resolution)]
    if args.allow_principle_point_shift:
        training_args.append("--allow_principle_point_shift")
    direct_argv = [args.python, str(args.source_root / "train_scene.py"), *training_args]
    argv = [args.python, str(args.runtime_root / "experiments/joint_instance/launch.py"),
            "reconstruct", *training_args]
    output_ply = model / f"point_cloud/iteration_{args.iterations}/scene_point_cloud.ply"
    job = {
        "id": f"joint-instance-20261015-reconstruct-{scene_id}",
        "argv": argv, "cwd": str(args.source_root),
        "purpose": f"Reconstruct independent official training scene {scene_id} from RGB and geometry",
        "training_scenes": [scene_id.rsplit("_", 1)[0]],
        "required_inputs": [str(path) for path in required],
        "draft_only": True, "direct_train_scene_argv": direct_argv,
        "expected_output": str(output_ply),
        "preparation": {"manifest": str(manifest_path),
                        "max_initial_points_requested": args.max_initial_points,
                        "annotation_contents_read": False,
                        "mesh_fields_used": ["x", "y", "z", "red", "green", "blue"],
                        "note": "Discovery checks aggregation/segs presence only; reconstruction uses RGB, poses and mesh geometry."},
        "subsequent_pipeline_argv": ["bash", str(args.source_root / "run_pipeline.sh"),
            "--python", args.python, "--base-path", str(base), "--point-cloud-path", str(output_ply)],
    }
    draft = base / "reconstruction-job.json"
    draft.write_text(json.dumps(job, indent=2) + "\n", encoding="utf-8")
    return {"scene_id": scene_id, "job": str(draft), "frames": len(manifest["frame_selection"]["frames"]),
            "initial_vertices": manifest["initial_point_cloud"]["vertices"],
            "direct_command": shlex.join(direct_argv), "expected_output": str(output_ply)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene-id", "--scene-ids", nargs="+", choices=SCENES, default=list(SCENES))
    parser.add_argument("--dataset-root", type=Path, default=Path("/root/autodl-tmp/saga/data/scannet-minimal/scans"))
    parser.add_argument("--sens-root", type=Path, default=Path("/saga-validation/joint-instance/raw-train"))
    parser.add_argument("--output-root", type=Path, default=Path("/saga-validation/joint-instance/train-scenes"))
    parser.add_argument("--frame-stride", type=int, default=20)
    parser.add_argument("--max-frames", type=int, default=200)
    parser.add_argument("--max-initial-points", type=int, default=200_000)
    parser.add_argument("--source-root", type=Path, default=SOURCE)
    parser.add_argument("--runtime-root", type=Path, default=RUNTIME)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--iterations", type=int, default=30_000)
    parser.add_argument("--resolution", type=int, default=-1)
    parser.add_argument("--allow-principle-point-shift", action="store_true",
                        help="Preserve off-centre ScanNet intrinsics; train_scene.py otherwise uses its original default.")
    args = parser.parse_args()
    if min(args.frame_stride, args.max_frames, args.max_initial_points, args.iterations) <= 0:
        parser.error("frame selection, point count and iterations must be positive")
    for scene_id in dict.fromkeys(args.scene_id):
        print(json.dumps(prepare(args, scene_id), indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

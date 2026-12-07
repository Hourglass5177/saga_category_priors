"""Make reduced-resolution copies of the prepared ScanNet++ scenes for the teacher pipeline.

The 4-step pipeline works at the image resolution it is given. ScanNet++ DSLR frames are
1920x1440 (ScanNet: 1296x968); at full size one scene needs ~29 GB VRAM, ~3.5 h of feature
training and 5.8 GB of masks. SAM and GroundingDINO resize internally to ~1024 / 800 px, so
2D masks lose little; the 3D Gaussians (and so the 3D evaluation) are unchanged.

Per scene only images and ``cameras.txt`` are rewritten; everything else is a symlink:

    <out>/<sid>/fastRecon/dense/sparse/0/{images/, cameras.txt, images.txt@, points3D.ply@}
    <out>/<sid>/output_models@ -> original output_models

Writes ``--config-out`` (same format as the input config, ``scenes`` pointing at the copies).

    python tools/scannetpp_downscale_scenes.py --config configs/benchmark/scannetpp_teacher.json \
        --scale 0.5 --out $W/outputs/benchmark/scenes_half \
        --config-out $W/outputs/benchmark/scannetpp_teacher_half.json
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

SPARSE = Path("fastRecon/dense/sparse/0")


def scale_camera_line(line: str, scale: float) -> str:
    """Rescale one PINHOLE / SIMPLE_PINHOLE line of a COLMAP cameras.txt.

    COLMAP puts the image origin at the corner of the top-left pixel, so focal lengths and
    the principal point scale exactly with the image.
    """
    if not line.strip() or line.startswith("#"):
        return line
    parts = line.split()
    cam_id, model, width, height, params = parts[0], parts[1], parts[2], parts[3], parts[4:]
    if model not in ("PINHOLE", "SIMPLE_PINHOLE"):
        raise ValueError(f"unsupported camera model {model}")
    new_w, new_h = round(int(width) * scale), round(int(height) * scale)
    new_params = [repr(float(p) * scale) for p in params]
    return " ".join([cam_id, model, str(new_w), str(new_h), *new_params]) + "\n"


def downscale_scene(src: Path, dst: Path, scale: float, quality: int) -> int:
    from PIL import Image

    src_sparse, dst_sparse = src / SPARSE, dst / SPARSE
    (dst_sparse / "images").mkdir(parents=True, exist_ok=True)
    lines = (src_sparse / "cameras.txt").read_text().splitlines(keepends=True)
    (dst_sparse / "cameras.txt").write_text("".join(scale_camera_line(l, scale) for l in lines))
    for name in ("images.txt", "points3D.ply", "points3D.txt", "points3D.bin"):
        if (src_sparse / name).exists() and not (dst_sparse / name).exists():
            os.symlink((src_sparse / name).resolve(), dst_sparse / name)
    if not (dst / "output_models").exists():
        os.symlink((src / "output_models").resolve(), dst / "output_models")
    count = 0
    for image in sorted((src_sparse / "images").iterdir()):
        target = dst_sparse / "images" / image.name
        if not target.exists():
            with Image.open(image) as im:
                size = (round(im.width * scale), round(im.height * scale))
                im.resize(size, Image.LANCZOS).save(target, quality=quality)
        count += 1
    return count


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--scale", type=float, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--config-out", type=Path, required=True)
    parser.add_argument("--quality", type=int, default=95)
    args = parser.parse_args()

    config = json.loads(args.config.read_text(encoding="utf-8"))
    new_scenes = {}
    for sid, root in config["scenes"].items():
        dst = args.out / sid
        n = downscale_scene(Path(root), dst, args.scale, args.quality)
        new_scenes[sid] = str(dst)
        print(f"{sid}: {n} images")
    config["scenes"] = new_scenes
    config["image_scale"] = args.scale
    config["source_config"] = str(args.config)
    args.config_out.parent.mkdir(parents=True, exist_ok=True)
    args.config_out.write_text(json.dumps(config, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

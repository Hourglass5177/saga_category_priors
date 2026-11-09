"""Score each predicted instance by how well the photographs agree with it.

Tiled clustering raises recall but also emits fragments: pieces of a chair, a strip of wall,
half a shelf. They survive every geometric test we tried -- they are compact (connectivity
0.96), object-sized (0.8 m) and mostly inside a real annotation. What they do *not* have is
photographic support: render the scene, look at the pixels an instance actually wins, and a
real object is covered by one segmentation mask view after view, while a fragment straddles
two things and is covered by none.

This is the teacher's "多视角回写" (9-11), using the pipeline's own winner-take-all renderer
(``render_with_max_contributor``) rather than a re-projection approximation. Votes are written
once, so thresholds can be swept offline without re-rendering.

    python tools/instance_vote.py --predictions ../outputs/merged_a0 \
        --masks ../amg_masks --scenes ../scratch/scenes6f.json \
        --saga-root <scannet-saga> --views 12 --output ../outputs/instance_votes.json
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

DEFAULT_ROOT = Path(
    "/mnt/data/3dgs-research/project/cloud-root/autodl-tmp/saga/data/scannet-saga"
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--masks", type=Path, required=True)
    parser.add_argument("--scenes", type=Path, required=True)
    parser.add_argument("--saga-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--views", type=int, default=12)
    parser.add_argument("--border", type=int, default=8, help="pixels from the image edge")
    parser.add_argument("--min-pixels", type=int, default=30,
                        help="pixels an instance must win in a view to count as visible there")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    import torch
    from gaussian_renderer import render_with_max_contributor
    from postprocess import _load_cameras
    from scene import GaussianModel
    from tools.render_instances import build_args

    scenes = json.loads(args.scenes.read_text(encoding="utf-8"))["scenes"]
    payload = {}
    for scene in scenes:
        root = args.saga_root / scene
        prediction_path = args.predictions / scene / "output.json"
        if not prediction_path.is_file():
            continue
        labels = np.asarray(json.loads(prediction_path.read_text())["point_labels"], dtype=np.int64)
        runtime = build_args(root)
        degree = runtime.sh_degree
        with open(runtime.point_cloud_path, "rb") as handle:
            header = handle.read(4096).decode("latin-1")
        if header.count("f_rest_"):
            degree = int(round((header.count("f_rest_") / 3 + 1) ** 0.5)) - 1
        model = GaussianModel(degree)
        model.load_ply(runtime.point_cloud_path)
        cameras = _load_cameras(runtime)
        step = max(1, len(cameras) // max(args.views, 1))
        chosen = cameras[::step][: args.views]

        ids = [int(value) for value in np.unique(labels) if value >= 0]
        total = {value: 0 for value in ids}
        supported = {value: 0 for value in ids}
        edge = {value: 0 for value in ids}
        visible_views = {value: 0 for value in ids}

        with torch.no_grad():
            background = torch.zeros(3, dtype=torch.float32, device="cuda")
            for camera in chosen:
                mask_path = args.masks / scene / f"{camera.image_name}.pt"
                if not mask_path.is_file():
                    continue
                stack = torch.load(mask_path, map_location="cpu", weights_only=False)
                covered = np.asarray(stack, dtype=bool).any(axis=0)
                if covered.shape != (camera.image_height, camera.image_width):
                    continue
                border = np.zeros_like(covered)
                border[: args.border, :] = True
                border[-args.border:, :] = True
                border[:, : args.border] = True
                border[:, -args.border:] = True
                render = render_with_max_contributor(camera, model, runtime, background)
                contributor = render["max_contributor"].detach().cpu().numpy().reshape(-1)
                contribution = render["max_contribute"].detach().cpu().numpy().reshape(-1)
                keep = contribution > 0
                owned = labels[contributor[keep]]
                owned = owned[owned >= 0]
                if not len(owned):
                    continue
                width = len(labels)
                counts = np.bincount(owned, minlength=width)
                hits = np.bincount(owned[covered.reshape(-1)[keep][labels[contributor[keep]] >= 0]],
                                   minlength=width)
                on_edge = np.bincount(owned[border.reshape(-1)[keep][labels[contributor[keep]] >= 0]],
                                      minlength=width)
                for value in ids:
                    count = int(counts[value])
                    if count == 0:
                        continue
                    total[value] += count
                    supported[value] += int(hits[value])
                    edge[value] += int(on_edge[value])
                    if count >= args.min_pixels:
                        visible_views[value] += 1

        payload[scene] = {
            str(value): {
                "pixels": total[value],
                "supported": supported[value],
                "ratio": round(supported[value] / total[value], 4) if total[value] else 0.0,
                "edge_ratio": round(edge[value] / total[value], 4) if total[value] else 0.0,
                "views": visible_views[value],
            }
            for value in ids
        }
        print(f"{scene}: {len(ids)} 实例，{len(chosen)} 视角", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"views": args.views, "scenes": payload},
                                      ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"scenes": len(payload)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

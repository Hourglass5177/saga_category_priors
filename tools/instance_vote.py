"""Score predicted instances by how cleanly the photographs explain them.

Tiled clustering raises recall but also emits fragments: pieces of a chair, a strip of wall,
half a shelf. They survive every geometric test we tried -- compact (connectivity 0.96),
object-sized (0.8 m), mostly inside a real annotation. What they lack is photographic
consistency: render the scene, take the pixels an instance actually wins, and a real object
is explained by *one* mask, view after view, while a fragment is spread over several.

This is the teacher's "多视角回写" (9-11) done with the pipeline's own winner-take-all
renderer (``render_with_max_contributor``) instead of a re-projection approximation. Per view
and instance we record:

* ``best``  -- the largest share of the instance's pixels that a single mask explains;
* ``n90``   -- how many masks are needed to explain 90% of those pixels (fragmentation);
* ``ratio`` -- share of pixels inside *any* mask (the weak signal, kept for comparison);
* ``edge``  -- share of pixels near the image border (the teacher's "滤掉图像边缘").

Votes are written once so thresholds can be swept offline without re-rendering.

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


def explainability(flat_masks: np.ndarray, pixels: np.ndarray) -> tuple[float, int]:
    """Best single-mask share and how many masks are needed to explain 90% of the pixels."""
    if len(pixels) == 0:
        return 0.0, 0
    cover = flat_masks[:, pixels].sum(axis=1) / len(pixels)
    ordered = np.sort(cover)[::-1]
    cumulative = np.cumsum(ordered)
    needed = int(np.searchsorted(cumulative, 0.9 * len(pixels)) + 1)
    return float(ordered[0]), max(needed, 1)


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
        stats = {value: {"pixels": 0, "supported": 0, "edge": 0, "views": 0,
                         "best_sum": 0.0, "best_views": 0, "n90_sum": 0} for value in ids}

        with torch.no_grad():
            background = torch.zeros(3, dtype=torch.float32, device="cuda")
            for camera in chosen:
                mask_path = args.masks / scene / f"{camera.image_name}.pt"
                if not mask_path.is_file():
                    continue
                stack = np.asarray(torch.load(mask_path, map_location="cpu",
                                              weights_only=False), dtype=bool)
                if stack.shape[1:] != (camera.image_height, camera.image_width):
                    continue
                flat = stack.reshape(len(stack), -1)
                covered = flat.any(axis=0)
                border = np.zeros((camera.image_height, camera.image_width), dtype=bool)
                border[: args.border, :] = True
                border[-args.border:, :] = True
                border[:, : args.border] = True
                border[:, -args.border:] = True
                border = border.reshape(-1)

                render = render_with_max_contributor(camera, model, runtime, background)
                contributor = render["max_contributor"].detach().cpu().numpy().reshape(-1)
                contribution = render["max_contribute"].detach().cpu().numpy().reshape(-1)
                owned = np.full(len(contributor), -1, dtype=np.int64)
                keep = contribution > 0
                owned[keep] = labels[contributor[keep]]

                for value in ids:
                    pixels = np.flatnonzero(owned == value)
                    if len(pixels) < args.min_pixels:
                        continue
                    entry = stats[value]
                    entry["pixels"] += len(pixels)
                    entry["supported"] += int(covered[pixels].sum())
                    entry["edge"] += int(border[pixels].sum())
                    entry["views"] += 1
                    best, needed = explainability(flat, pixels)
                    entry["best_sum"] += best
                    entry["best_views"] += 1
                    entry["n90_sum"] += needed

        payload[scene] = {}
        for value in ids:
            entry = stats[value]
            if entry["pixels"] == 0:
                continue
            payload[scene][str(value)] = {
                "pixels": entry["pixels"],
                "supported": entry["supported"],
                "ratio": round(entry["supported"] / entry["pixels"], 4),
                "edge_ratio": round(entry["edge"] / entry["pixels"], 4),
                "views": entry["views"],
                "best": round(entry["best_sum"] / max(entry["best_views"], 1), 4),
                "n90": round(entry["n90_sum"] / max(entry["best_views"], 1), 3),
            }
        print(f"{scene}: {len(payload[scene])} 实例，{len(chosen)} 视角", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"views": args.views, "scenes": payload},
                                      ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"scenes": len(payload)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

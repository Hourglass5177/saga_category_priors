#!/usr/bin/env python3
"""GroundingDINO+SAM on A0 host crops.

Full-frame tiles miss small books; this runs the teacher detector inside each
selected host's projected bbox, maps boxes/masks back to the full image, and
keeps host/source metadata.  No GT target location is used.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from tools.category_grounding import CANONICAL, nms
from tools.host_candidate_cut import load_xyz, project


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--scene-root", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--masks-dir", type=Path, required=True)
    parser.add_argument("--groundingdino-config", type=Path, required=True)
    parser.add_argument("--groundingdino-weights", type=Path, required=True)
    parser.add_argument("--sam-checkpoint", type=Path, required=True)
    parser.add_argument("--hosts", nargs="+", type=int, required=True)
    parser.add_argument("--classes", nargs="+", default=["book", "speaker", "socket", "wall socket", "electrical outlet", "power outlet", "trash can"])
    parser.add_argument("--box-threshold", type=float, default=0.35)
    parser.add_argument("--text-threshold", type=float, default=0.35)
    parser.add_argument("--limit-frames", type=int, default=0)
    parser.add_argument("--host-tiles", type=int, default=1)
    args = parser.parse_args()

    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "third_party/GroundingDINO"))
    from groundingdino.util.inference import Model
    from postprocess import _load_cameras
    from segment_anything import SamPredictor, sam_model_registry
    from tools.tail_recovery import build_args

    root = args.scene_root.resolve()
    xyz = load_xyz(root / "output_models/point_cloud/iteration_30000/scene_point_cloud.ply")
    labels = np.asarray(json.loads((args.predictions / "output.json").read_text())["point_labels"], dtype=np.int64)
    cameras = _load_cameras(build_args(root))
    if args.limit_frames:
        cameras = cameras[: args.limit_frames]
    model = Model(model_config_path=str(args.groundingdino_config),
                  model_checkpoint_path=str(args.groundingdino_weights))
    sam = sam_model_registry["vit_h"](checkpoint=str(args.sam_checkpoint)).to("cuda")
    predictor = SamPredictor(sam)
    prompt_to_class = {str(p).lower(): CANONICAL.get(str(p).lower(), str(p).lower()) for p in args.classes}
    args.masks_dir.mkdir(parents=True, exist_ok=True)
    by_frame = {}
    for index, camera in enumerate(cameras, 1):
        image_path = args.images / f"{camera.image_name}.jpg"
        bgr = cv2.imread(str(image_path))
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = bgr.shape[:2]
        predictor.set_image(rgb)
        for host in args.hosts:
            host_xyz = xyz[labels == host]
            if len(host_xyz) < 20:
                continue
            u, v, front = project(camera, host_xyz)
            inside = front & (u >= 0) & (u < camera.image_width) & (v >= 0) & (v < camera.image_height)
            if inside.sum() < 20:
                continue
            x0, x1 = int(max(0, u[inside].min())), int(min(w, u[inside].max() + 1))
            y0, y1 = int(max(0, v[inside].min())), int(min(h, v[inside].max() + 1))
            margin = int(0.2 * max(x1 - x0, y1 - y0))
            x0, x1 = max(0, x0 - margin), min(w, x1 + margin)
            y0, y1 = max(0, y0 - margin), min(h, y1 + margin)
            if x1 - x0 < 64 or y1 - y0 < 64:
                continue
            # optional overlapping tiles inside the host crop
            hh, ww = y1 - y0, x1 - x0
            tiles = []
            if args.host_tiles <= 1:
                tiles = [(x0, y0, x1, y1)]
            else:
                tw, th = ww // args.host_tiles, hh // args.host_tiles
                step_x, step_y = int(tw * 0.8), int(th * 0.8)
                for ty in range(y0, max(y0 + 1, y1 - th + 1), step_y):
                    for tx in range(x0, max(x0 + 1, x1 - tw + 1), step_x):
                        tiles.append((tx, ty, min(x1, tx + tw), min(y1, ty + th)))
            boxes, scores, names = [], [], []
            for tx0, ty0, tx1, ty1 in tiles:
                crop = bgr[ty0:ty1, tx0:tx1]
                if crop.shape[0] < 32 or crop.shape[1] < 32:
                    continue
                det = model.predict_with_classes(image=crop, classes=list(args.classes),
                                                 box_threshold=args.box_threshold, text_threshold=args.text_threshold)
                for box, score, cid in zip(det.xyxy, det.confidence, det.class_id):
                    if cid is None:
                        continue
                    prompt = str(args.classes[int(cid)]).lower()
                    boxes.append([box[0] + tx0, box[1] + ty0, box[2] + tx0, box[3] + ty0])
                    scores.append(float(score)); names.append(prompt_to_class.get(prompt, prompt))
            keep = nms(boxes, scores, [sorted(set(names)).index(c) for c in names], 0.6) if boxes else []
            for idx in keep:
                box = boxes[int(idx)]; cls = names[int(idx)]; score = scores[int(idx)]
                mask, sam_scores, _ = predictor.predict(box=np.asarray(box, np.float32), multimask_output=True)
                mask = mask[int(np.argmax(sam_scores))]
                if mask.sum() < 16:
                    continue
                key = f"{camera.image_name}_{host}_{cls}_{idx:03d}.png"
                cv2.imwrite(str(args.masks_dir / key), (mask.astype(np.uint8) * 255))
                by_frame.setdefault(camera.image_name, []).append({
                    "frame": camera.image_name, "class": cls, "score": round(score, 4),
                    "box": [round(float(x), 2) for x in box], "mask_file": key,
                    "area": int(mask.sum()), "host": int(host), "source": "host_crop",
                })
        print(f"[{index}/{len(cameras)}] {camera.image_name}: {len(by_frame.get(camera.image_name, []))}", flush=True)
    rows = []
    for frame, items in by_frame.items():
        # per-frame overlap removal, larger to smaller
        for rank, item in enumerate(sorted(items, key=lambda r: -r["area"])):
            mask = cv2.imread(str(args.masks_dir / item["mask_file"]), cv2.IMREAD_GRAYSCALE) > 0
            for smaller in sorted(items, key=lambda r: r["area"])[:rank]:
                other = cv2.imread(str(args.masks_dir / smaller["mask_file"]), cv2.IMREAD_GRAYSCALE) > 0
                mask &= ~other
            cv2.imwrite(str(args.masks_dir / item["mask_file"]), (mask.astype(np.uint8) * 255))
            if mask.sum() >= 16:
                item["area"] = int(mask.sum()); rows.append(item)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"rows": rows, "detections": len(rows), "hosts": args.hosts,
                                       "note": "host-crop GroundingDINO+SAM; no GT target location"},
                                      ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"detections": len(rows)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

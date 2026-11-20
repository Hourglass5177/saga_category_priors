#!/usr/bin/env python3
"""Category-conditioned GroundingDINO + SAM detection ledger.

Runs the teacher's original 2D detector (GroundingDINO) with category prompts,
tiles for small objects, then SAM box prompts.  Masks are made disjoint per frame
by subtracting smaller objects from larger ones (Details Matter-style overlap
removal).  No GT is read.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


CANONICAL = {
    "book": "book",
    "speaker": "speaker",
    "socket": "socket",
    "wall socket": "socket",
    "electrical outlet": "socket",
    "power outlet": "socket",
    "trash can": "trash can",
}


def nms(boxes, scores, classes, threshold=0.6):
    if len(boxes) == 0:
        return np.zeros(0, np.int64)
    boxes = np.asarray(boxes, float)
    scores = np.asarray(scores, float)
    classes = np.asarray(classes, int)
    order = np.argsort(-scores)
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        rest = order[1:]
        if not rest.size:
            break
        xx1 = np.maximum(boxes[i, 0], boxes[rest, 0])
        yy1 = np.maximum(boxes[i, 1], boxes[rest, 1])
        xx2 = np.minimum(boxes[i, 2], boxes[rest, 2])
        yy2 = np.minimum(boxes[i, 3], boxes[rest, 3])
        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        area_i = (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
        area_r = (boxes[rest, 2] - boxes[rest, 0]) * (boxes[rest, 3] - boxes[rest, 1])
        iou = inter / np.maximum(area_i + area_r - inter, 1e-8)
        order = rest[(iou < threshold) | (classes[rest] != classes[i])]
    return np.asarray(keep, np.int64)


def tiles_for(width, height, n, overlap=0.2):
    if n <= 1:
        return [(0, 0, width, height)]
    tile_w, tile_h = width // n, height // n
    step_x, step_y = int(tile_w * (1 - overlap)), int(tile_h * (1 - overlap))
    out = []
    for y in range(0, max(1, height - tile_h + 1), step_y):
        for x in range(0, max(1, width - tile_w + 1), step_x):
            out.append((x, y, min(width, x + tile_w), min(height, y + tile_h)))
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--masks-dir", type=Path, required=True)
    parser.add_argument("--groundingdino-config", type=Path, required=True)
    parser.add_argument("--groundingdino-weights", type=Path, required=True)
    parser.add_argument("--sam-checkpoint", type=Path, required=True)
    parser.add_argument("--classes", nargs="+", default=["book", "speaker", "socket", "wall socket", "electrical outlet", "power outlet", "trash can"])
    parser.add_argument("--tiles", type=int, default=2)
    parser.add_argument("--box-threshold", type=float, default=0.35)
    parser.add_argument("--text-threshold", type=float, default=0.35)
    parser.add_argument("--nms-threshold", type=float, default=0.6)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "third_party/GroundingDINO"))
    from groundingdino.util.inference import Model
    from segment_anything import SamPredictor, sam_model_registry

    model = Model(model_config_path=str(args.groundingdino_config),
                  model_checkpoint_path=str(args.groundingdino_weights))
    sam = sam_model_registry["vit_h"](checkpoint=str(args.sam_checkpoint)).to("cuda")
    predictor = SamPredictor(sam)
    prompt_to_class = {str(p).lower(): CANONICAL.get(str(p).lower(), str(p).lower()) for p in args.classes}
    args.masks_dir.mkdir(parents=True, exist_ok=True)

    images = sorted(args.images.glob("*.jpg"))
    if args.limit:
        images = images[: args.limit]
    ledger = []
    for index, image_path in enumerate(images, 1):
        bgr = cv2.imread(str(image_path))
        if bgr is None:
            continue
        h, w = bgr.shape[:2]
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        boxes, scores, class_names = [], [], []
        for x0, y0, x1, y1 in tiles_for(w, h, args.tiles):
            crop = bgr[y0:y1, x0:x1]
            det = model.predict_with_classes(
                image=crop, classes=list(args.classes),
                box_threshold=args.box_threshold, text_threshold=args.text_threshold,
            )
            for box, score, cid in zip(det.xyxy, det.confidence, det.class_id):
                if cid is None:
                    continue
                prompt = str(args.classes[int(cid)]).lower()
                cls = prompt_to_class.get(prompt, prompt)
                boxes.append([box[0] + x0, box[1] + y0, box[2] + x0, box[3] + y0])
                scores.append(float(score))
                class_names.append(cls)
        keep = nms(boxes, scores, [sorted(set(class_names)).index(c) for c in class_names], args.nms_threshold) if boxes else []
        if len(keep):
            boxes = [boxes[i] for i in keep]
            scores = [scores[i] for i in keep]
            class_names = [class_names[i] for i in keep]
        # SAM on full RGB
        masks = []
        if boxes:
            predictor.set_image(rgb)
            for box in boxes:
                mask, sam_scores, _ = predictor.predict(box=np.asarray(box, np.float32), multimask_output=True)
                masks.append(mask[int(np.argmax(sam_scores))])
        # overlap removal: subtract smaller masks from larger ones
        areas = [int(m.sum()) for m in masks]
        order = np.argsort(-np.asarray(areas))
        for rank, i in enumerate(order):
            if rank == 0:
                continue
            for j in order[:rank]:
                masks[j] = masks[j] & ~masks[i]
        frame_rows = []
        for idx, (box, score, cls, mask) in enumerate(zip(boxes, scores, class_names, masks)):
            if mask.sum() < 16:
                continue
            name = f"{image_path.stem}_{cls}_{idx:03d}.png"
            cv2.imwrite(str(args.masks_dir / name), (mask.astype(np.uint8) * 255))
            frame_rows.append({
                "frame": image_path.stem, "class": cls, "score": round(score, 4),
                "box": [round(float(v), 2) for v in box],
                "mask_file": name, "area": int(mask.sum()),
            })
        ledger.extend(frame_rows)
        print(f"[{index}/{len(images)}] {image_path.stem}: {len(frame_rows)}", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({
        "images": len(images), "detections": len(ledger),
        "classes": sorted({row["class"] for row in ledger}), "rows": ledger,
        "note": "GroundingDINO+SAM, tiled, per-frame overlap removal; no GT",
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"images": len(images), "detections": len(ledger)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

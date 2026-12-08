"""Second GroundingDINO+SAM pass on zoomed tiles, small-object classes only (GPU).

ScanNet++ small objects are mostly visible but never detected with their own class at
full-image scale (ledger 1.4: 53 of 123 covered only by masks of other classes such as
cabinet, 14 not covered at all). Following the advisor's notes (crop and enlarge small
targets; drop observations at image borders), every view is split into 2 x 2 overlapping
tiles (``--tile`` of the image side, step ``1 - tile``); GroundingDINO resizes each tile to
its usual input size, which enlarges objects by 1 / ``--tile``. The caption is the full
32-class prompt of step 1 (so a socket still competes with wall and cabinet), but only
detections of the small-object channel are kept, boxes touching an inner tile border are
dropped, and the SAM mask is pasted back into the full image.

Output per view: ``<out>/masks/<name>.pt`` (bool [M, H, W], original orientation) and
``<out>/labels/<name>.pt`` (32-class indices), the same layout as step 1, so semantic
voting and the per-Gaussian vote accumulator read them unchanged.

    python tools/zoom_detect.py --images <scene>/fastRecon/dense/sparse/0/images \
        --out <work>/<scene>/zoom --sam-checkpoint ... --dino-checkpoint ... --dino-config ...
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CHANNEL = ("plant", "flower", "foliage", "painting", "socket", "book", "switch", "lamp",
           "lighting", "speaker", "fan", "cup", "phone", "trash can")


def tiles(width: int, height: int, tile: float) -> list[tuple[int, int, int, int]]:
    tw, th = int(round(width * tile)), int(round(height * tile))
    xs = sorted({0, width - tw})
    ys = sorted({0, height - th})
    return [(x, y, x + tw, y + th) for y in ys for x in xs]


def touches_inner_border(box, tile_box, width, height, margin=2.0) -> bool:
    x1, y1, x2, y2 = box
    tx1, ty1, tx2, ty2 = tile_box
    w, h = tx2 - tx1, ty2 - ty1
    if x1 <= margin and tx1 > 0:
        return True
    if y1 <= margin and ty1 > 0:
        return True
    if x2 >= w - margin and tx2 < width:
        return True
    if y2 >= h - margin and ty2 < height:
        return True
    return False


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sam-checkpoint", required=True)
    parser.add_argument("--dino-checkpoint", required=True)
    parser.add_argument("--dino-config", required=True)
    parser.add_argument("--tile", type=float, default=0.6)
    parser.add_argument("--box-threshold", type=float, default=0.35)
    parser.add_argument("--nms-threshold", type=float, default=0.8)
    parser.add_argument("--keep", nargs="+", default=list(CHANNEL))
    args = parser.parse_args()

    import cv2
    import torch
    import torchvision
    from groundingdino.util.inference import Model
    from segment_anything import SamPredictor, sam_model_registry
    from tqdm import tqdm

    from grounded_SAM_masks import span_predict_with_classes
    from postprocess import DEFAULT_CLASSES

    classes = list(DEFAULT_CLASSES)
    keep_ids = {classes.index(name) for name in args.keep if name in classes}
    sam = SamPredictor(sam_model_registry["vit_h"](checkpoint=args.sam_checkpoint).to("cuda"))
    dino = Model(model_config_path=args.dino_config, model_checkpoint_path=args.dino_checkpoint)
    (args.out / "masks").mkdir(parents=True, exist_ok=True)
    (args.out / "labels").mkdir(parents=True, exist_ok=True)
    names = sorted(e for e in os.listdir(args.images) if e.endswith(".jpg"))
    kept_total = 0
    for name in tqdm(names):
        stem = os.path.splitext(name)[0]
        if (args.out / "labels" / f"{stem}.pt").is_file() or (args.out / "done" / stem).is_file():
            continue
        image = cv2.imread(str(args.images / name))
        height, width = image.shape[:2]
        masks, labels = [], []
        for tile_box in tiles(width, height, args.tile):
            x1, y1, x2, y2 = tile_box
            crop = np.ascontiguousarray(image[y1:y2, x1:x2])
            detections = span_predict_with_classes(dino, crop, classes, args.box_threshold)
            if len(detections.xyxy) == 0:
                continue
            order = torchvision.ops.nms(torch.from_numpy(detections.xyxy),
                                        torch.from_numpy(detections.confidence),
                                        args.nms_threshold).numpy()
            chosen = [i for i in order
                      if detections.class_id[i] is not None
                      and int(detections.class_id[i]) in keep_ids
                      and not touches_inner_border(detections.xyxy[i], tile_box, width, height)]
            if not chosen:
                continue
            sam.set_image(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
            for i in chosen:
                predicted, scores, _ = sam.predict(box=detections.xyxy[i], multimask_output=True)
                full = np.zeros((height, width), dtype=bool)
                full[y1:y2, x1:x2] = predicted[int(np.argmax(scores))]
                masks.append(torch.from_numpy(full))
                labels.append(int(detections.class_id[i]))
        if masks:
            torch.save(torch.stack(masks), args.out / "masks" / f"{stem}.pt")
            torch.save(torch.tensor(labels, dtype=torch.int64), args.out / "labels" / f"{stem}.pt")
            kept_total += len(masks)
        else:
            (args.out / "done").mkdir(exist_ok=True)
            (args.out / "done" / stem).touch()
    print(f"zoom masks kept: {kept_total} over {len(names)} views")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

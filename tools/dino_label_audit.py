"""Audit how step 1 (``grounded_SAM_masks.py``) turns GroundingDINO boxes into class ids.

Measured on 48 ScanNet scenes, the stored 2D labels are 68% "chair" (chair:table 38:1
against a GT ratio of about 4:1) and contain no "trash can" at all. The suspected cause
is the phrase path: ``get_phrases_from_posmap`` joins every caption token above
``text_threshold`` into one phrase ("chair table"), and ``phrases2classes`` returns the
*first* class in list order that is a substring of it ("chair" is index 0), dropping a
phrase such as "trash" that contains no full class name.

For the same frames and the *same kept boxes* (same ``box_threshold`` filter on the
max token probability, same class-agnostic NMS as step 1), this tool compares:

``phrase``  the pipeline's current mapping (``predict`` -> ``phrases2classes``)
``span``    per-class token-span scoring: mean token probability over each class's own
            token span, argmax over classes (GroundingDINO's COCO-eval method,
            ``demo/test_ap_on_coco.py``); no ``text_threshold``, no substring matching

each with and without the 90-degree rotation that step 1 applies. On scenes with ScanNet
2D label images (``--gt2d-root``) a box's GT class is the majority SAGA20 class of the GT
pixels in its central half; accuracy is reported over boxes whose GT class is SAGA20.

    python tools/dino_label_audit.py --scenes configs/baseline/phase1-scenes.json \
        --saga-root <scannet-saga> --gt2d-root <scannet-2d/scans> --tsv <labels.tsv> \
        --config <GroundingDINO_SwinT_OGC.py> --checkpoint <groundingdino_swint_ogc.pth> \
        --frames-per-scene 2 --gt-frames 30 --output <out>
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import sys
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CLASSES = [
    "chair", "table", "plant", "flower", "foliage", "tv", "painting", "sofa",
    "cabinet", "bed", "wall", "floor", "ceiling", "person", "socket", "remote",
    "key", "book", "lighting", "switch", "door", "window", "lamp", "speaker",
    "computer", "fan", "refrigerator", "robot", "cup", "vase", "phone", "trash can",
]  # grounded_SAM_masks.py default order
# step-1 class name -> SAGA20 canonical name (None = not a SAGA20 class)
TO_SAGA = {"flower": "plant", "foliage": "plant", "lighting": "lamp"}
IMAGES = "fastRecon/dense/sparse/0/images"


def class_spans(caption: str, classes: list[str]) -> list[list[list[int]]]:
    """Character span of each class name inside ``". ".join(classes)``."""
    spans, cursor = [], 0
    for name in classes:
        start = caption.index(name, cursor)
        spans.append([[start, start + len(name)]])
        cursor = start + len(name)
    return spans


def gt_class_of_box(label_saga: np.ndarray, box: np.ndarray) -> str | None:
    """Majority SAGA20 class of GT pixels in the central half of an xyxy box."""
    x0, y0, x1, y1 = box
    cx, cy, w, h = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 2, (y1 - y0) / 2
    xa, xb = int(max(cx - w / 2, 0)), int(min(cx + w / 2, label_saga.shape[1]))
    ya, yb = int(max(cy - h / 2, 0)), int(min(cy + h / 2, label_saga.shape[0]))
    patch = label_saga[ya:yb, xa:xb].ravel()
    patch = patch[patch >= 0]
    if len(patch) == 0:
        return None
    values, counts = np.unique(patch, return_counts=True)
    return int(values[np.argmax(counts)])


def load_label_map(tsv: Path) -> dict[int, str | None]:
    """ScanNet raw category id -> SAGA20 canonical name via the project taxonomy."""
    from category_priors.taxonomy import load_taxonomy

    taxonomy = load_taxonomy()
    result: dict[int, str | None] = {}
    with tsv.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            name = None
            for column in ("category", "raw_category"):
                try:
                    name = taxonomy.map_label("scannet200", row[column])
                except KeyError:
                    name = None
                if name:
                    break
            result[int(row["id"])] = name
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scenes", type=Path, required=True)
    parser.add_argument("--saga-root", type=Path, required=True)
    parser.add_argument("--gt2d-root", type=Path, default=None)
    parser.add_argument("--tsv", type=Path, default=None)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--frames-per-scene", type=int, default=2)
    parser.add_argument("--gt-frames", type=int, default=30)
    parser.add_argument("--box-threshold", type=float, default=0.35)
    parser.add_argument("--text-threshold", type=float, default=0.35)
    parser.add_argument("--nms", type=float, default=0.8)
    parser.add_argument("--vis", type=int, default=6, help="overlay images to write")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    import cv2
    import torch
    from PIL import Image
    import torchvision
    from groundingdino.util.inference import Model, predict
    from groundingdino.util.vl_utils import create_positive_map_from_span
    from category_priors.taxonomy import load_taxonomy

    saga = [name.lower() for name in load_taxonomy().canonical_classes]
    saga_index = {name: i for i, name in enumerate(saga)}
    to_saga = [saga_index.get(TO_SAGA.get(name, name)) for name in CLASSES]

    model = Model(str(args.config), str(args.checkpoint), device="cuda")
    # identical caption for both paths: predict() lower-cases and appends "." itself
    caption = ". ".join(CLASSES) + "."
    tokenized = model.model.tokenizer(caption)
    positive = create_positive_map_from_span(tokenized, class_spans(caption, CLASSES)).cuda()

    label_map = load_label_map(args.tsv) if args.tsv else {}
    scenes = json.loads(args.scenes.read_text(encoding="utf-8"))["scenes"]
    gt_scenes = {path.name for path in args.gt2d_root.iterdir()} if args.gt2d_root else set()

    lut = {value: saga_index[name] for value, name in label_map.items() if name in saga_index}
    variants = [(rot, mapping) for rot in (True, False) for mapping in ("phrase", "span")]
    counts = {f"{'rot' if r else 'norot'}-{m}": Counter() for r, m in variants}
    correct = {key: [0, 0] for key in counts}
    confusion = {key: Counter() for key in counts}
    boxes_total = {"rot": 0, "norot": 0}
    args.output.mkdir(parents=True, exist_ok=True)
    vis_written = 0

    for scene in scenes:
        image_dir = args.saga_root / scene / IMAGES
        if not image_dir.is_dir():
            continue
        frames = sorted(image_dir.iterdir())
        has_gt = scene in gt_scenes and args.tsv is not None
        take = args.gt_frames if has_gt else args.frames_per_scene
        picks = [frames[i] for i in np.linspace(0, len(frames) - 1, num=min(take, len(frames)),
                                                dtype=int)]
        archive = None
        if has_gt:
            archive = zipfile.ZipFile(args.gt2d_root / scene / f"{scene}_2d-label-filt.zip")
        for frame in picks:
            image = cv2.imread(str(frame))
            label_saga = None
            if archive is not None:
                index = int(frame.stem.split("-")[-1])
                raw = np.array(Image.open(io.BytesIO(archive.read(f"label-filt/{index}.png"))))
                if raw.shape[:2] != image.shape[:2]:
                    raw = cv2.resize(raw, (image.shape[1], image.shape[0]),
                                     interpolation=cv2.INTER_NEAREST)
                label_saga = np.full(raw.shape, -1, dtype=np.int64)
                for value in np.unique(raw):
                    if int(value) in lut:
                        label_saga[raw == value] = lut[int(value)]
            for rot in (True, False):
                tag = "rot" if rot else "norot"
                img = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE) if rot else image
                gt_img = (np.rot90(label_saga, k=-1) if (rot and label_saga is not None)
                          else label_saga)
                tensor = Model.preprocess_image(img).to("cuda")
                with torch.no_grad():
                    boxes, logits, phrases = predict(
                        model=model.model, image=tensor, caption=caption,
                        box_threshold=args.box_threshold, text_threshold=args.text_threshold,
                        device="cuda")
                    outputs = model.model(tensor[None], captions=[caption])
                prob = outputs["pred_logits"].sigmoid()[0]
                keep = prob.max(dim=1)[0] > args.box_threshold
                class_prob = (prob[keep] @ positive.T).cpu().numpy()
                span_ids = class_prob.argmax(axis=1)
                phrase_ids = Model.phrases2classes(phrases=phrases, classes=CLASSES)
                if len(phrase_ids) != len(span_ids):
                    raise SystemExit(f"{frame}: phrase/span box count mismatch")
                h, w = img.shape[:2]
                xyxy = (boxes * torch.tensor([w, h, w, h])).numpy()
                xyxy[:, :2] -= xyxy[:, 2:] / 2
                xyxy[:, 2:] += xyxy[:, :2]
                order = torchvision.ops.nms(torch.from_numpy(xyxy), logits, args.nms).numpy()
                boxes_total[tag] += len(order)
                for mapping, ids in (("phrase", phrase_ids), ("span", span_ids)):
                    key = f"{tag}-{mapping}"
                    for i in order:
                        name = CLASSES[int(ids[i])] if ids[i] is not None else "<none>"
                        counts[key][name] += 1
                        if gt_img is None or ids[i] is None:
                            continue
                        truth = gt_class_of_box(gt_img, xyxy[i])
                        if truth is None:
                            continue
                        predicted = to_saga[int(ids[i])]
                        correct[key][1] += 1
                        correct[key][0] += int(predicted == truth)
                        if predicted != truth:
                            confusion[key][f"{saga[truth]}->{CLASSES[int(ids[i])]}"] += 1
                if vis_written < args.vis and not rot and label_saga is not None:
                    canvas = img.copy()
                    for i in order:
                        x0, y0, x1, y1 = xyxy[i].astype(int)
                        a = CLASSES[int(phrase_ids[i])] if phrase_ids[i] is not None else "-"
                        b = CLASSES[int(span_ids[i])]
                        color = (0, 200, 0) if a == b else (0, 0, 255)
                        cv2.rectangle(canvas, (x0, y0), (x1, y1), color, 2)
                        cv2.putText(canvas, f"{a}|{b}", (x0 + 2, y0 + 16),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
                    cv2.imwrite(str(args.output / f"vis_{scene}_{frame.stem}.jpg"), canvas)
                    vis_written += 1
        print(f"{scene}: done", flush=True)

    report = {
        "box_threshold": args.box_threshold, "text_threshold": args.text_threshold,
        "nms": args.nms, "boxes_after_nms": boxes_total,
        "distribution": {key: dict(value.most_common()) for key, value in counts.items()},
        "gt2d_accuracy": {key: {"correct": c, "scored": n, "accuracy": (c / n if n else None)}
                          for key, (c, n) in correct.items()},
        "top_confusions": {key: value.most_common(15) for key, value in confusion.items()},
    }
    (args.output / "label_audit.json").write_text(json.dumps(report, ensure_ascii=False,
                                                             indent=1), encoding="utf-8")
    print(json.dumps({"boxes": boxes_total, "accuracy": report["gt2d_accuracy"],
                      "chair_share": {k: v.get("chair", 0) / max(sum(v.values()), 1)
                                      for k, v in counts.items()},
                      "trash_can": {k: v.get("trash can", 0) for k, v in counts.items()}},
                     ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

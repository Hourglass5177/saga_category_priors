"""Do the pipeline's GroundingDINO+SAM masks find the small GT objects? (CPU, image space only)

Unlike ``tools/mask_lift_probe.py`` (which defines an object's pixels through a rendered
reconstruction), this compares the masks with the GT visible masks of
``tools/make_gt_object_masks.py`` -- projected GT vertices with a depth buffer -- so the
answer does not depend on how well the 3DGS model reconstructs the object.

Per small object (same definition and numbering as ``make_gt_object_masks.py``), over the
frames where its visible mask has >= ``--min-pixels`` pixels:

    verdict          detected       a mask of its own class covers >= 50 % of it in >= 1 frame
                     wrong_class    some mask covers >= 50 %, never one of its own class
                     undetected     no mask covers >= 50 % in any frame
                     never_visible  no frame with >= ``--min-pixels`` visible pixels
    detected_views   frames with an own-class covering mask, of ``visible_views``
    best_own_iou     best IoU of an own-class mask with its visible mask (is the mask the object?)
    own_area_ratio   smallest (mask area / visible area) over own-class covering masks
    covering         classes of the covering masks (frame counts)

    python tools/mask_recall_2d.py --object-masks <dir of make_gt_object_masks npz> \
        --saga-root <spp-t1h/saga_root> --work <spp-t1h/work> --scenes scenes.json --output recall.json
"""
from __future__ import annotations

import json
import sys
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PLY = "output_models/point_cloud/iteration_30000/scene_point_cloud.ply"


def scene_records(scene: str, args, saga20: list[str]) -> list[dict]:
    import torch

    from arguments import ModelParams, PipelineParams
    from category_priors.semantic_voting import load_mask_and_labels
    from postprocess import DEFAULT_CLASSES, _load_cameras
    from tools.mask_lift_probe import class_of_label

    data = np.load(args.object_masks / f"{scene}.npz")
    objects = json.loads(str(data["objects"]))
    frames = {name for name in data.files if name not in ("seed_xyz", "seed_id", "objects")}
    base = args.saga_root / scene
    parser = ArgumentParser()
    ModelParams(parser), PipelineParams(parser)
    parser.add_argument("--classes", nargs="+", default=list(DEFAULT_CLASSES))
    run_args = parser.parse_args([
        "--sh_degree", "3",
        "--images_path", str(base / "fastRecon/dense/sparse/0/images"),
        "--sparse_path", str(base / "fastRecon/dense/sparse/0"),
        "--point_cloud_path", str(base / PLY),
        "--masks_path", str(args.work / scene / "masks"),
        "--labels_path", str(args.work / scene / "labels"),
    ])
    classes_32 = tuple(DEFAULT_CLASSES)
    n = len(objects)
    visible_views = np.zeros(n, np.int64)
    detected_views = np.zeros(n, np.int64)
    best_own = np.zeros(n)
    best_any = np.zeros(n)
    best_own_iou = np.zeros(n)
    best_any_iou = np.zeros(n)
    area_ratio = np.full(n, np.inf)
    covering: list[dict] = [{} for _ in range(n)]
    for camera in _load_cameras(run_args):
        if camera.image_name not in frames:
            continue
        gt_map = torch.from_numpy(data[camera.image_name].astype(np.int64))
        loaded = load_mask_and_labels(run_args, camera)
        masks, labels = loaded if loaded is not None else (torch.zeros((0, *gt_map.shape), dtype=torch.bool), torch.zeros(0))
        names = [class_of_label(int(l), classes_32, saga20) for l in labels.tolist()]
        raw = [classes_32[int(l)] for l in labels.tolist()]
        areas = masks.flatten(1).sum(1).numpy() if len(masks) else np.zeros(0)
        for k in torch.unique(gt_map[gt_map >= 0]).tolist():
            target = gt_map == k
            size = int(target.sum())
            if size < args.min_pixels:
                continue
            visible_views[k] += 1
            if not len(masks):
                continue
            inter = (masks & target).flatten(1).sum(1).numpy()
            cover = inter / size
            iou = inter / (areas + size - inter)
            own = np.asarray([name == objects[k]["class"] for name in names])
            best_any[k] = max(best_any[k], cover.max())
            best_any_iou[k] = max(best_any_iou[k], iou.max())
            if own.any():
                best_own[k] = max(best_own[k], cover[own].max())
                best_own_iou[k] = max(best_own_iou[k], iou[own].max())
            hit = cover >= 0.5
            if (hit & own).any():
                detected_views[k] += 1
                area_ratio[k] = min(area_ratio[k], float((areas[hit & own] / size).min()))
            for i in np.flatnonzero(hit):
                covering[k][raw[i]] = covering[k].get(raw[i], 0) + 1
    records = []
    for k, obj in enumerate(objects):
        if visible_views[k] == 0:
            verdict = "never_visible"
        elif best_own[k] >= 0.5:
            verdict = "detected"
        elif best_any[k] >= 0.5:
            verdict = "wrong_class"
        else:
            verdict = "undetected"
        records.append({
            "scene": scene, "index": k, "class": obj["class"], "gt_instance": obj["gt_instance"],
            "verdict": verdict, "visible_views": int(visible_views[k]),
            "detected_views": int(detected_views[k]),
            "best_own_cover": round(float(best_own[k]), 3), "best_any_cover": round(float(best_any[k]), 3),
            "best_own_iou": round(float(best_own_iou[k]), 3), "best_any_iou": round(float(best_any_iou[k]), 3),
            "own_area_ratio": None if not np.isfinite(area_ratio[k]) else round(float(area_ratio[k]), 2),
            "covering": dict(sorted(covering[k].items(), key=lambda kv: -kv[1])[:5]),
        })
    return records


def summarise(rows: list[dict]) -> dict:
    visible = [r for r in rows if r["verdict"] != "never_visible"]
    detected = [r for r in visible if r["verdict"] == "detected"]
    counts = {v: sum(r["verdict"] == v for r in rows)
              for v in ("detected", "wrong_class", "undetected", "never_visible")}
    wrong: dict[str, int] = {}
    for r in rows:
        if r["verdict"] == "wrong_class":
            top = next(iter(r["covering"]), None)
            wrong[top] = wrong.get(top, 0) + 1
    return {
        "n": len(rows), **counts,
        "detect_rate_of_visible": round(len(detected) / len(visible), 3) if visible else None,
        "clean_own_iou50": sum(r["best_own_iou"] >= 0.5 for r in visible),
        "detected_view_frac_median": round(float(np.median(
            [r["detected_views"] / r["visible_views"] for r in detected])), 3) if detected else None,
        "own_area_ratio_median": round(float(np.median(
            [r["own_area_ratio"] for r in detected])), 2) if detected else None,
        "wrong_class_as": dict(sorted(wrong.items(), key=lambda kv: -kv[1])),
    }


def main() -> int:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--object-masks", type=Path, required=True)
    parser.add_argument("--saga-root", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--scenes", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--min-pixels", type=int, default=20)
    args = parser.parse_args()

    from category_priors.taxonomy import load_taxonomy

    saga20 = [name.lower() for name in load_taxonomy().canonical_classes]
    rows = []
    for scene in json.loads(args.scenes.read_text())["scenes"]:
        rows += scene_records(scene, args, saga20)
        print(scene, json.dumps(summarise([r for r in rows if r["scene"] == scene])), flush=True)
    classes = sorted({r["class"] for r in rows})
    result = {"summary": summarise(rows),
              "by_class": {c: summarise([r for r in rows if r["class"] == c]) for c in classes},
              "records": rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=1, ensure_ascii=False))
    print(json.dumps(result["summary"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

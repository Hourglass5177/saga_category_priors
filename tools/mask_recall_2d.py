"""Do a 2D front-end's masks find the GT objects, under their own class? (CPU, image space only)

Unlike ``tools/mask_lift_probe.py`` (which defines an object's pixels through a rendered
reconstruction), this compares masks with the GT visible masks of
``tools/make_gt_object_masks.py`` -- projected GT vertices with a depth buffer -- so the
answer does not depend on how well the 3DGS model reconstructs the object.

Masks come either from the pipeline layout (``--work``: ``<work>/<scene>/{masks,labels}/<frame>.pt``,
32-class label indices) or from ``tools/open_vocab_2d.py`` (``--pred``:
``<pred>/<scene>/<frame>.json``, COCO RLE masks at full resolution with a free-text name each,
mapped to SAGA20 by ``category_priors.open_vocab_names.name_to_class`` plus ``--name-map``).

Per GT object (small ones, and with ``make_gt_object_masks.py --include-large`` the large ones
as a guardrail), over the frames where its visible mask has >= ``--min-pixels`` pixels:

    verdict          detected       a mask of its own class covers >= 50 % of it in >= 1 frame
                     wrong_class    some mask covers >= 50 %, never one of its own class
                     undetected     no mask covers >= 50 % in any frame
                     never_visible  no frame with >= ``--min-pixels`` visible pixels
    detected_views   frames with an own-class covering mask, of ``visible_views``
    best_own_iou     best IoU of an own-class mask with its visible mask (is the mask the object?)
    own_area_ratio   smallest (mask area / visible area) over own-class covering masks
    covering         names of the covering masks (frame counts)

Per mask of a small target class (``SMALL_TARGETS``): it is a hit if >= 50 % of it lies on GT
objects of its class or it covers >= 50 % of one; the hit share is a precision proxy (GT maps
hold SAGA20 objects with >= 100 vertices only, so it is a lower bound). A covering own-class
mask that covers >= 2 GT objects of its class at once is a "group" mask (a row of books).

    python tools/mask_recall_2d.py --object-masks <make_gt_object_masks dir> \
        --saga-root <spp-t1h/saga_root> {--work <spp-t1h/work> | --pred <open_vocab_2d out>} \
        --scenes scenes.json --output recall.json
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


def pred_frame(path: Path, height: int, width: int, name_map: dict):
    """Masks (bool [M, H, W] at camera resolution), SAGA20 classes, names, frame stats."""
    import torch
    import torch.nn.functional as F
    from pycocotools import mask as rle

    from category_priors.open_vocab_names import name_to_class

    data = json.loads(path.read_text(encoding="utf-8"))
    items = data["masks"]
    out = torch.zeros((len(items), height, width), dtype=torch.bool)
    for i, item in enumerate(items):
        full = torch.from_numpy(rle.decode(item["rle"]).astype(np.float32))
        if full.shape != (height, width):
            full = F.interpolate(full[None, None], size=(height, width), mode="area")[0, 0]
        out[i] = full >= 0.5
    names = [item["name"] for item in items]
    return out, [name_to_class(n, name_map) for n in names], names, \
        {"secs": data.get("secs"), "gpu_mib": data.get("gpu_mib")}


def scene_records(scene: str, args, saga20: list[str], name_map: dict) -> tuple[list[dict], dict]:
    import torch

    from arguments import ModelParams, PipelineParams
    from category_priors.open_vocab_names import SMALL_TARGETS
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
    work = args.work if args.work is not None else Path("/nonexistent")
    run_args = parser.parse_args([
        "--sh_degree", "3",
        "--images_path", str(base / "fastRecon/dense/sparse/0/images"),
        "--sparse_path", str(base / "fastRecon/dense/sparse/0"),
        "--point_cloud_path", str(base / PLY),
        "--masks_path", str(work / scene / "masks"),
        "--labels_path", str(work / scene / "labels"),
    ])
    classes_32 = tuple(DEFAULT_CLASSES)
    n = len(objects)
    obj_class = [o["class"] for o in objects]
    visible_views = np.zeros(n, np.int64)
    detected_views = np.zeros(n, np.int64)
    best_own = np.zeros(n)
    best_any = np.zeros(n)
    best_own_iou = np.zeros(n)
    area_ratio = np.full(n, np.inf)
    covering: list[dict] = [{} for _ in range(n)]
    stats = {"frames": 0, "masks": 0, "secs": [], "gpu_mib": [],
             "target_masks": {}, "target_hits": {}, "own_cover_masks": {}, "group_masks": {}}
    for camera in _load_cameras(run_args):
        if camera.image_name not in frames:
            continue
        gt_map = torch.from_numpy(data[camera.image_name].astype(np.int64))
        height, width = gt_map.shape
        if args.pred is not None:
            path = args.pred / scene / f"{camera.image_name}.json"
            if not path.is_file():
                continue
            masks, classes, names, frame_stats = pred_frame(path, height, width, name_map)
            for key in ("secs", "gpu_mib"):
                if frame_stats[key] is not None:
                    stats[key].append(frame_stats[key])
        else:
            loaded = load_mask_and_labels(run_args, camera)
            masks, labels = loaded if loaded is not None else \
                (torch.zeros((0, height, width), dtype=torch.bool), torch.zeros(0))
            classes = [class_of_label(int(l), classes_32, saga20) for l in labels.tolist()]
            names = [classes_32[int(l)] for l in labels.tolist()]
        stats["frames"] += 1
        stats["masks"] += len(masks)
        if not len(masks):
            for k in torch.unique(gt_map[gt_map >= 0]).tolist():
                visible_views[k] += int((gt_map == k).sum()) >= args.min_pixels
            continue
        flat_masks = masks.flatten(1)
        areas = flat_masks.sum(1).numpy()
        present = [k for k in torch.unique(gt_map[gt_map >= 0]).tolist()]
        cover = {}
        for k in present:
            target = gt_map == k
            size = int(target.sum())
            inter = (flat_masks & target.flatten()).sum(1).numpy()
            cover[k] = (inter / size, inter, size)
            if size < args.min_pixels:
                continue
            visible_views[k] += 1
            frac, _, _ = cover[k]
            iou = inter / (areas + size - inter)
            own = np.asarray([c == obj_class[k] for c in classes])
            best_any[k] = max(best_any[k], frac.max())
            if own.any():
                best_own[k] = max(best_own[k], frac[own].max())
                best_own_iou[k] = max(best_own_iou[k], iou[own].max())
            hit = frac >= 0.5
            if (hit & own).any():
                detected_views[k] += 1
                area_ratio[k] = min(area_ratio[k], float((areas[hit & own] / size).min()))
            for i in np.flatnonzero(hit):
                covering[k][names[i]] = covering[k].get(names[i], 0) + 1
        # precision proxy and group masks for masks of the small target classes
        for i, cls in enumerate(classes):
            if cls not in SMALL_TARGETS or areas[i] == 0:
                continue
            same = [k for k in present if obj_class[k] == cls]
            on_same = sum(int(cover[k][1][i]) for k in same) / areas[i]
            covers = [k for k in same if cover[k][0][i] >= 0.5]
            stats["target_masks"][cls] = stats["target_masks"].get(cls, 0) + 1
            if on_same >= 0.5 or covers:
                stats["target_hits"][cls] = stats["target_hits"].get(cls, 0) + 1
            if covers:
                stats["own_cover_masks"][cls] = stats["own_cover_masks"].get(cls, 0) + 1
                if len(covers) >= 2:
                    stats["group_masks"][cls] = stats["group_masks"].get(cls, 0) + 1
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
            "scene": scene, "index": k, "class": obj["class"], "small": obj.get("small", True),
            "gt_instance": obj["gt_instance"], "verdict": verdict,
            "visible_views": int(visible_views[k]), "detected_views": int(detected_views[k]),
            "best_own_cover": round(float(best_own[k]), 3), "best_any_cover": round(float(best_any[k]), 3),
            "best_own_iou": round(float(best_own_iou[k]), 3),
            "own_area_ratio": None if not np.isfinite(area_ratio[k]) else round(float(area_ratio[k]), 2),
            "covering": dict(sorted(covering[k].items(), key=lambda kv: -kv[1])[:5]),
        })
    return records, stats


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
        "clean_rate_of_visible": round(sum(r["best_own_iou"] >= 0.5 for r in visible) / len(visible), 3)
        if visible else None,
        "detected_view_frac_median": round(float(np.median(
            [r["detected_views"] / r["visible_views"] for r in detected])), 3) if detected else None,
        "own_area_ratio_median": round(float(np.median(
            [r["own_area_ratio"] for r in detected])), 2) if detected else None,
        "wrong_class_as": dict(sorted(wrong.items(), key=lambda kv: -kv[1])),
    }


def merge_stats(all_stats: list[dict]) -> dict:
    out = {"frames": 0, "masks": 0, "precision_proxy": {}, "group_rate": {}}
    totals = {key: {} for key in ("target_masks", "target_hits", "own_cover_masks", "group_masks")}
    secs, gpu = [], []
    for s in all_stats:
        out["frames"] += s["frames"]
        out["masks"] += s["masks"]
        secs += s["secs"]
        gpu += s["gpu_mib"]
        for key in totals:
            for c, v in s[key].items():
                totals[key][c] = totals[key].get(c, 0) + v
    for c, m in totals["target_masks"].items():
        out["precision_proxy"][c] = {"masks": m, "hits": totals["target_hits"].get(c, 0),
                                     "rate": round(totals["target_hits"].get(c, 0) / m, 3)}
    for c, m in totals["own_cover_masks"].items():
        out["group_rate"][c] = round(totals["group_masks"].get(c, 0) / m, 3)
    all_m = sum(totals["target_masks"].values())
    out["precision_proxy_all"] = round(sum(totals["target_hits"].values()) / all_m, 3) if all_m else None
    out["masks_per_frame"] = round(out["masks"] / out["frames"], 1) if out["frames"] else None
    out["secs_per_frame_median"] = round(float(np.median(secs)), 2) if secs else None
    out["gpu_mib_max"] = int(max(gpu)) if gpu else None
    return out


def main() -> int:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--object-masks", type=Path, required=True)
    parser.add_argument("--saga-root", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--work", type=Path, default=None)
    source.add_argument("--pred", type=Path, default=None)
    parser.add_argument("--name-map", type=Path, default=None)
    parser.add_argument("--scenes", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--min-pixels", type=int, default=20)
    args = parser.parse_args()

    from category_priors.open_vocab_names import load_name_map
    from category_priors.taxonomy import load_taxonomy

    saga20 = [name.lower() for name in load_taxonomy().canonical_classes]
    name_map = load_name_map(args.name_map)
    rows, all_stats = [], []
    for scene in json.loads(args.scenes.read_text())["scenes"]:
        records, stats = scene_records(scene, args, saga20, name_map)
        rows += records
        all_stats.append(stats)
        print(scene, json.dumps(summarise([r for r in records if r["small"]])), flush=True)
    small = [r for r in rows if r["small"]]
    large = [r for r in rows if not r["small"]]
    classes = sorted({r["class"] for r in small})
    result = {"summary": summarise(small),
              "large": summarise(large) if large else None,
              "masks": merge_stats(all_stats),
              "by_class": {c: summarise([r for r in small if r["class"] == c]) for c in classes},
              "records": rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=1, ensure_ascii=False))
    print(json.dumps({"small": result["summary"], "large": result["large"],
                      "masks": {k: v for k, v in result["masks"].items() if k != "precision_proxy"}},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

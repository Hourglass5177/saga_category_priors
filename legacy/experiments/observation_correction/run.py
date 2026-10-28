"""Small fixed-observation experiment using the existing scene and SAM tools."""
from __future__ import annotations

import argparse
from collections import defaultdict, deque
from dataclasses import asdict
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .common import OUTPUT, SCENES, TRAIN_SCENES, old_plan, read, write, snapshot_npz
from .data import evaluation_3d_spec, scene_spec, selected_frames


def _seed_masks(scene_id, frame):
    """Reuse existing masks only as automatic localization proposals."""
    spec = scene_spec(scene_id)
    stem = Path(frame).stem
    if scene_id in TRAIN_SCENES:
        path = spec["evidence_root"] / "proposals" / (stem + ".npz")
        with np.load(path, allow_pickle=False) as z:
            shape = tuple(z["shape"])
            masks = np.unpackbits(z["packed"], count=int(np.prod(shape))).reshape(shape).astype(bool)
        prompts = read(path.with_suffix(".prompts.json"))
        groups = read(path.with_suffix(".groups.json"))
        scores = prompts["scores_diagnostic_only"]
        for group, indices in enumerate(groups):
            chosen = int(np.argmax(scores[group]))
            mask = masks[indices[chosen]]
            point = np.asarray(prompts["unit_points"][group]) * [mask.shape[1], mask.shape[0]]
            yield mask, float(scores[group][chosen]), point.tolist()
    else:
        import torch
        from experiments.category_relations.common import interior_point
        path = spec["scene_root"] / "saga/masks" / (stem + ".pt")
        masks = torch.load(path, map_location="cpu", weights_only=True).numpy().astype(bool)
        for mask in masks:
            if mask.any():
                yield mask, None, interior_point(mask)


def _round_robin(rows):
    groups = defaultdict(deque)
    for row in rows:
        groups[row["category"] or "unknown"].append(row)
    while groups:
        for category in sorted(list(groups)):
            yield groups[category].popleft()
            if not groups[category]:
                del groups[category]


def _views(scene, frames, seed, members):
    from category_priors.object_verification.observation import CameraView, cameras_independent
    center = np.median(scene.xyz[members], axis=0)
    candidates = []
    if not hasattr(scene, "_visibility_counts"):
        scene._visibility_counts = {}
    for row in frames:
        stem = Path(row["name"]).stem
        camera = scene.cameras[stem]
        ray = center - camera.center_scene
        if stem not in scene._visibility_counts:
            data = scene.data(stem)
            scene._visibility_counts[stem] = np.bincount(
                data["ids"][data["positive"]], minlength=len(scene.xyz))
        visible = int(scene._visibility_counts[stem][members].sum())
        if not visible or np.linalg.norm(ray) <= 0:
            continue
        geometry = CameraView(camera.uid, tuple(ray), tuple(camera.center_scene),
                              float(np.linalg.norm(ray)))
        candidates.append((stem != seed, -visible, stem, camera, geometry))
    selected, geometries = [], []
    for _, _, stem, camera, geometry in sorted(candidates, key=lambda r: r[:3]):
        if not all(cameras_independent(geometry, previous) for previous in geometries):
            continue
        selected.append(dict(camera_uid=camera.uid, image_name=stem,
                             rgb=camera.image_path,
                             role="construction" if len(selected) < 2 else "heldout"))
        geometries.append(geometry)
        if len(selected) == 3:
            return selected
    return []


def prepare(scene_id, root=OUTPUT):
    from category_priors.effective_repair_core import g2_members
    from category_priors.category_relations import apply_scene_deltas
    from .models import Models, SceneRuntime
    folder = Path(root) / "场景" / scene_id
    if (folder / "目标.json").exists():
        existing = read(folder / "目标.json")
        if existing["objects"]:
            return existing
    scene = SceneRuntime(scene_id, root=root)
    frames = selected_frames(scene_id)
    snapshot_npz(folder / "geometry.npz", xyz=scene.xyz, rgb=scene.rgb)
    # Contributions are shared across all targets and methods.
    for frame in frames:
        scene.data(frame["name"])
    models = Models(root=root)
    pool = []
    for frame in (frames[0], frames[len(frames) // 2]):
        stem = Path(frame["name"]).stem
        chosen_masks = []
        rows = sorted(_seed_masks(scene_id, stem),
                      key=lambda r: (-(r[1] if r[1] is not None else 0.),
                                     -int(r[0].sum())))
        for mask, quality, point in rows:
            area = int(mask.sum())
            if area < 64 or area > .8 * mask.size:
                continue
            if any(np.count_nonzero(mask & previous) /
                   max(1, np.count_nonzero(mask | previous)) > .8
                   for previous in chosen_masks):
                continue
            chosen_masks.append(mask)
            semantics = models.classify(scene, stem, mask)
            category = semantics.get("top1")
            if category in ("wall", "floor", "ceiling"):
                continue
            identifier = f"{stem}-{len(chosen_masks):03d}"
            path = folder / "定位" / (identifier + ".npz")
            snapshot_npz(path, mask=mask)
            cosines = semantics.get("cosines")
            score = float((1 + max(cosines)) / 2) if cosines else 0.
            pool.append(dict(seed_view=stem, seed_point=point, seed_mask=str(path),
                             seed_quality=quality, category=category, semantic_score=score))
            print("定位", scene_id, identifier, category, flush=True)
            if len(chosen_masks) >= 24:
                break
    objects, selected_members, rejected = [], [], []
    for row in _round_robin(pool):
        with np.load(row["seed_mask"], allow_pickle=False) as z:
            mask = z["mask"]
        measurement = scene.alpha(row["seed_view"], mask[None], np.ones(mask.shape, bool))
        members = g2_members(measurement.inside_mass, measurement.visible_mass[None])["members"]
        if len(members) < 3:
            rejected.append(dict(**row, reason="no_members"))
            continue
        if any(len(np.intersect1d(members, old)) / max(1, len(np.union1d(members, old))) > .5
               for old in selected_members):
            rejected.append(dict(**row, reason="duplicate_localization"))
            continue
        views = _views(scene, frames, row["seed_view"], members)
        if not views:
            # A sparse frame sample can miss co-visible views. Use only the
            # existing cameras and RGBs, retaining the same independence rule.
            all_frames = [dict(name=name) for name in sorted(scene.cameras)]
            views = _views(scene, all_frames, row["seed_view"], members)
        if len(views) != 3 or views[0]["image_name"] != row["seed_view"]:
            rejected.append(dict(**row, reason="insufficient_independent_views"))
            continue
        uid = f"目标{len(objects) + 1:03d}"
        member_file = folder / "目标" / uid / "源成员.npz"
        snapshot_npz(member_file, members=members)
        objects.append(dict(**row, uid=uid, members_file=str(member_file), views=views,
                            target_scope="whole_instance"))
        selected_members.append(members)
        print("固定目标", scene_id, uid, row["category"], len(members), flush=True)
        if len(objects) == 12:
            break
    empty = dict(point_labels=np.full(len(scene.xyz), -1, np.int64).tolist(), instances={})
    proposals = [
        dict(uid=row["uid"], confirmed_target=members, confirmed_external=[],
             **{"class": row["category"] or "unknown", "score": row["semantic_score"]})
        for row, members in zip(objects, selected_members)
    ]
    baseline = apply_scene_deltas(empty, proposals, scene_id=scene_id)
    baseline_file = folder / "来源场景.json"
    write(baseline_file, baseline["payload"])
    result = dict(scene_id=scene_id, gaussian_count=len(scene.xyz), objects=objects,
                  baseline_file=str(baseline_file), rejected=rejected,
                  evaluation_3d=evaluation_3d_spec(scene_id),
                  source_rule="existing_mask_localization_then_fixed_point_and_box",
                  selection_uses_annotations=False)
    write(folder / "目标.json", result)
    scene.close()
    models.close()
    return result


def observe(scene_id, root=OUTPUT):
    """Freeze one point-and-box observation per construction camera."""
    from scipy.ndimage import binary_erosion
    from category_priors.observation_evidence import coverage_foreground
    from category_priors.object_verification.model_adapter import prior_crop, reliable_prompt_point
    from .models import Models, SceneRuntime

    folder = Path(root) / "场景" / scene_id
    meta = read(folder / "目标.json")
    expected = [folder / "观察" / obj["uid"] / view["image_name"] / "observation.json"
                for obj in meta["objects"] for view in obj["views"]
                if view["role"] == "construction"]
    if expected and all(path.is_file() for path in expected):
        print("固定观察已齐全", scene_id, len(expected), flush=True)
        return
    scene, models = SceneRuntime(scene_id, root=root), Models(root=root)
    binding = next(iter(old_plan()["bindings"].values()))
    prior = read(read(binding["spec"]["path"])["priors"])["global"]
    statistic = "shrunk" if "shrunk" in prior else "raw"
    diagonal = math.exp(prior[statistic]["geometry"]["log_bbox_diag_m"]["q50"])
    for obj in meta["objects"]:
        with np.load(obj["members_file"], allow_pickle=False) as saved:
            members = saved["members"]
        cameras = set()
        for view in obj["views"]:
            if view["role"] != "construction":
                continue
            uid, frame = view["camera_uid"], view["image_name"]
            if uid in cameras:
                raise ValueError("Duplicate physical camera in fixed observations")
            cameras.add(uid)
            dest = folder / "观察" / obj["uid"] / frame
            if (dest / "observation.json").exists():
                continue
            row = dict(camera_uid=uid, image_name=frame, rgb=view["rgb"],
                       object_id=obj["uid"], category=obj["category"], status="unlocalized")
            data, camera = scene.data(frame), scene.cameras[frame]
            source = scene.project(frame, members)
            if not source.any():
                write(dest / "observation.json", row)
                continue
            visible_ids = np.unique(data["ids"][source])
            depths = camera.optical_z_m(scene.xyz[visible_ids])
            depths = depths[depths > 0]
            if not len(depths):
                row["status"] = "no_positive_optical_depth"
                write(dest / "observation.json", row)
                continue
            yy, xx = np.where(source)
            box = [float(xx.min()), float(yy.min()), float(xx.max() + 1), float(yy.max() + 1)]
            crop = prior_crop(image_shape=source.shape, bbox_xyxy=box,
                              focal_geometric_mean=math.sqrt(camera.fx * camera.fy),
                              prior_diagonal_m=diagonal, positive_optical_z=float(np.median(depths)))
            encoded, crop_valid = crop.extract(data["rgb"])
            valid = crop.mask_to_image(crop_valid)
            locator = SimpleNamespace(bbox_xyxy=box, anchor_ids=members, support_ids=members)
            point = reliable_prompt_point(
                locator=locator, contributor_ids=data["ids"],
                max_contribution=data["maximum"], opacity=data["opacity"], valid_pixels=valid)
            point_image = None if point is None else list(point["point_image_xy"])
            box_crop = list(crop.image_to_crop_box(box, clip=True))
            row["actual_input"] = dict(crop=asdict(crop), box_crop=box_crop, point_image=point_image)
            if point is None:
                row["status"] = "no_reliable_point"
                write(dest / "observation.json", row)
                print("缺少可靠正点", scene_id, obj["uid"], frame, flush=True)
                continue
            alternatives = models.sam._sam_masks(
                image=encoded, crop=crop, box_crop=box_crop,
                point_crop=crop.image_to_crop_points(np.asarray(point_image)),
                uid=uid.replace(":", "-"))
            qualities = np.asarray([alternative.sam_quality for alternative in alternatives])
            masks = np.stack([alternative.mask_image for alternative in alternatives]).astype(bool)
            masks &= valid[None]
            chosen = int(np.argmax(qualities))
            selected = masks[chosen]
            unknown_ids = scene.unknown_ids(frame)
            occlusion_unknown = np.isin(data["ids"], unknown_ids)
            foreground = coverage_foreground(selected, valid, data["ids"], data["maximum"],
                                             data["opacity"], unknown_ids)
            # Both sides use the exact same crop and occlusion exclusions.
            measurement = scene.alpha(frame, selected[None], valid)
            positive = measurement.inside_mass[0]
            visible = measurement.visible_mass
            negative = np.maximum(0., visible - positive)
            domain_area, source_area = max(1, int(valid.sum())), max(1, int((source & valid).sum()))
            areas = masks.sum(axis=(1, 2))
            boundary = valid & ~binary_erosion(valid, border_value=0)
            features = dict(
                projected_area_fraction=float(source_area / domain_area),
                crop_scale=float(1024 / max(crop.width, crop.height)),
                mask_source_area_ratio=float(selected.sum() / source_area),
                touches_boundary=float(bool(np.any(selected & boundary))),
                alternative_area_spread=float((areas.max() - areas.min()) / domain_area),
                sam_quality=float(qualities[chosen]),
            )
            snapshot_npz(dest / "prediction.npz", sam=selected, alternatives=masks,
                         qualities=qualities, source=source, actual_observed_pixels=valid,
                         coverage_foreground=foreground, occlusion_unknown_pixels=occlusion_unknown)
            snapshot_npz(dest / "mass.npz", positive=positive, negative=negative, visible=visible)
            row.update(status="complete", features=features, chosen=chosen,
                       qualities=qualities.tolist(), point=point, prior_diagonal_m=diagonal)
            write(dest / "observation.json", row)
            print("固定观察", scene_id, obj["uid"], frame, int(selected.sum()),
                  int(foreground.sum()), flush=True)
    scene.close()
    models.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("prepare", "observe", "fit", "report", "inspect"))
    parser.add_argument("--scene", default="all")
    args = parser.parse_args()
    scenes = SCENES if args.scene == "all" else (args.scene,)
    if not set(scenes).issubset(SCENES):
        raise ValueError("Scene outside the requested comparison")
    if args.stage == "prepare":
        for scene_id in scenes:
            prepare(scene_id)
    elif args.stage == "observe":
        for scene_id in scenes:
            observe(scene_id)
    elif args.stage == "fit":
        from .analysis import fit_and_evaluate
        fit_and_evaluate(root=OUTPUT)
    elif args.stage == "report":
        from .analysis import fit_and_evaluate
        fit_and_evaluate(root=OUTPUT)
    else:
        import torch
        print(dict(torch=torch.__version__, cuda=torch.cuda.is_available(),
                   scenes=list(scenes)), flush=True)


if __name__ == "__main__":
    main()

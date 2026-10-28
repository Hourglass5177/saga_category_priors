"""Static results and actual Gaussian renders for the frozen paired experiment.

``build`` is CPU-only. ``render`` is an explicit GPU command to be scheduled by
the existing supervisor; importing this module or building HTML never allocates
CUDA memory. Every camera is shared across all seven arms. No web viewer is
created and no input image is edited by a generative model.
"""
from __future__ import annotations

import argparse
import colorsys
import csv
import hashlib
import html
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .evaluate import (ARMS, SCENES, load_completed_grid, read_json, resolve,
                       write_csv, write_json)
from .common import load_regions, marked_image, runtime_path, slug, view_folder


NEW_ARMS = ('A', 'B', 'C', 'D', 'E')


def uid_color(uid):
    """Stable across arms and processes; this digest is only a color palette."""
    number = int.from_bytes(hashlib.blake2s(str(uid).encode(), digest_size=4).digest(), "little")
    rgb = colorsys.hsv_to_rgb((number % 104729) / 104729., .62 + ((number >> 16) % 20) / 100., .94)
    return np.round(np.asarray(rgb) * 255).astype(np.uint8)


def point_colors(prediction, identities):
    palette = np.full((len(identities) + 1, 3), 48, dtype=np.uint8)
    for row in identities:
        palette[row["slot_id"]] = uid_color(row["uid"])
    return palette[prediction.instance_ids.numpy()]


def load_xyz(path):
    from plyfile import PlyData
    vertex = PlyData.read(str(path), mmap=True)["vertex"]
    return np.column_stack([vertex[axis] for axis in ("x", "y", "z")]).astype(np.float32)


def export_ply(path, xyz, colors, prediction, identities):
    """Color every original Gaussian center; do not remove unlabeled points."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    export_ids = np.full(len(identities) + 1, -1, dtype=np.int32)
    for row in identities:
        export_ids[row["slot_id"]] = row["export_id"]
    dtype = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                      ("red", "u1"), ("green", "u1"), ("blue", "u1"), ("instance_id", "<i4")])
    labels = prediction.instance_ids.numpy()
    with path.open("wb") as stream:
        header = ("ply\nformat binary_little_endian 1.0\n"
            "comment Original Gaussian centers with stable UID colors; not a reconstructed mesh\n"
            f"element vertex {len(xyz)}\nproperty float x\nproperty float y\nproperty float z\n"
            "property uchar red\nproperty uchar green\nproperty uchar blue\nproperty int instance_id\nend_header\n")
        stream.write(header.encode("ascii"))
        for start in range(0, len(xyz), 500000):
            stop = min(start + 500000, len(xyz))
            rows = np.empty(stop - start, dtype=dtype)
            for index, axis in enumerate(("x", "y", "z")):
                rows[axis] = xyz[start:stop, index]
            for index, channel in enumerate(("red", "green", "blue")):
                rows[channel] = colors[start:stop, index]
            rows["instance_id"] = export_ids[labels[start:stop]]
            stream.write(rows.tobytes())
    write_json(path.with_suffix(".instances.json"), dict(scene_id=prediction.scene_id,
        point_domain="all_original_gaussian_centers_in_original_order", background_rgb=[48, 48, 48],
        instances=[dict(**row, rgb=uid_color(row["uid"]).tolist()) for row in identities]))


def load_cameras(spec, base):
    """Use the existing text COLMAP convention; no CUDA allocation here."""
    # colmap_loader is imported only by the explicit render stage. The CPU
    # report reads camera records already written by that stage instead.
    from scene.colmap_loader import read_extrinsics_text, read_intrinsics_text
    sparse = resolve(base, spec["sparse_path"])
    images = resolve(base, spec["images_path"])
    extrinsics = read_extrinsics_text(str(sparse / "images.txt"))
    intrinsics = read_intrinsics_text(str(sparse / "cameras.txt"))
    result = []
    for index, item in enumerate(sorted(extrinsics.values(), key=lambda row: Path(row.name).stem)):
        intrinsic = intrinsics[item.camera_id]
        if intrinsic.model != "PINHOLE":
            raise ValueError("Report renderer preserves the existing PINHOLE camera convention")
        rgb_path = images / Path(item.name).name
        if not rgb_path.is_file():
            alternatives = sorted(path for path in images.iterdir() if path.is_file() and path.stem == Path(item.name).stem)
            if len(alternatives) != 1:
                raise FileNotFoundError(f"Missing/ambiguous RGB for {item.name}")
            rgb_path = alternatives[0]
        with Image.open(rgb_path) as image:
            width, height = image.size
        fx, fy, _, _ = intrinsic.params
        result.append(dict(uid=f"{spec['scene_id']}:{Path(item.name).stem}", index=index,
            image_name=Path(item.name).stem, image_path=str(rgb_path), width=width, height=height,
            fx=float(fx * width / intrinsic.width), fy=float(fy * height / intrinsic.height),
            rotation=item.qvec2rotmat().tolist(), translation=item.tvec.tolist()))
    if not result:
        raise ValueError("No cameras available for actual Gaussian rendering")
    return result


def project(camera, xyz):
    camera_xyz = np.asarray(xyz) @ np.asarray(camera["rotation"]).T + np.asarray(camera["translation"])
    with np.errstate(divide="ignore", invalid="ignore"):
        xy = camera_xyz[:, :2] / camera_xyz[:, 2, None] * [camera["fx"], camera["fy"]]
    xy += [(camera["width"] - 1) / 2, (camera["height"] - 1) / 2]
    inside = (camera_xyz[:, 2] > 0) & np.isfinite(xy).all(1) & (xy[:, 0] >= 0) & (xy[:, 0] < camera["width"])
    inside &= (xy[:, 1] >= 0) & (xy[:, 1] < camera["height"])
    return xy, inside


def sampled(points, maximum=2048):
    return points[np.linspace(0, len(points) - 1, maximum, dtype=np.int64)] if len(points) > maximum else points


def best_camera(cameras, xyz):
    if not len(xyz):
        return cameras[0], 0
    selected, best = cameras[0], -1.
    points = sampled(xyz)
    for camera in cameras:
        xy, inside = project(camera, points)
        score = float(inside.sum())
        if inside.any():
            extent = np.ptp(xy[inside], axis=0)
            score *= .25 + min(float(np.prod(extent) / (camera["width"] * camera["height"])), 1.)
        if score > best:
            selected, best = camera, score
    if best <= 0 and len(points) < len(xyz):
        # A sampled miss is not proof that the object is outside every camera.
        # Check all centers before labelling it geometrically unobservable.
        for camera in cameras:
            count, low, high = 0, np.full(2, np.inf), np.full(2, -np.inf)
            for start in range(0, len(xyz), 100000):
                xy, inside = project(camera, xyz[start:start + 100000])
                count += int(inside.sum())
                if inside.any():
                    low = np.minimum(low, xy[inside].min(0))
                    high = np.maximum(high, xy[inside].max(0))
            score = count * (.25 + min(float(np.prod(high - low) / (camera['width'] * camera['height'])), 1.)) if count else 0.
            if score > best:
                selected, best = camera, score
    return selected, best


def load_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def evaluation_gt_members(evaluation, scene_id):
    """Evaluation-only target support, never used to change predictions."""
    result = {}
    for domain_name, domain in evaluation["domains"].items():
        source = domain["inputs"][scene_id]
        with np.load(source["target_path"], allow_pickle=False) as data:
            ids = data["instance_ids"]
        mapping = np.load(source["mapping_path"], allow_pickle=False)
        for identifier in np.unique(ids[ids > 0]):
            selected = mapping[ids == identifier]
            result[(domain_name, int(identifier))] = np.unique(selected[selected >= 0])
    return result


def native_camera(camera):
    import math
    import torch
    from scene.cameras import Camera
    rgb = np.asarray(Image.open(camera["image_path"]).convert("RGB"))
    tensor = torch.tensor(rgb.transpose(2, 0, 1).copy(), dtype=torch.float32) / 255.
    result = Camera(colmap_id=camera["index"], R=np.asarray(camera["rotation"]).T,
        T=np.asarray(camera["translation"]), FoVx=2 * math.atan(camera["width"] / (2 * camera["fx"])),
        FoVy=2 * math.atan(camera["height"] / (2 * camera["fy"])), image=tensor,
        gt_alpha_mask=None, image_name=camera["image_name"], uid=camera["index"], cx=None, cy=None)
    return result, rgb


def render_scene(renderer, cameras, predictions, identities, output):
    """Render with an existing NativeMeasurementRenderer or compatible object.

    The caller owns GPU scheduling and lifetime. The real alpha rasterizer uses
    the original positions, scales, rotations and opacities in every condition.
    Only override_color changes. Colors denote stable source UIDs, not GT IDs.
    """
    import torch
    from gaussian_renderer import render
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    colors = {arm: point_colors(predictions[arm], identities[arm]) for arm in ARMS}
    records = []
    for camera in cameras:
        native, rgb = native_camera(camera)
        rgb_path = output / "rgb" / (camera["image_name"] + ".jpg")
        rgb_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(rgb).save(rgb_path, quality=94)
        files = {}
        for arm in ARMS:
            color = torch.tensor(colors[arm], dtype=torch.float32, device="cuda") / 255.
            with torch.no_grad():
                image = render(native, renderer.gaussians, renderer.pipeline, renderer.background,
                               override_color=color)["render"].clamp(0, 1)
            pixels = (image.permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
            path = output / arm / (camera["image_name"] + ".png")
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(pixels).save(path)
            files[arm] = str(path)
            del color, image
        records.append(dict(camera=camera, rgb=str(rgb_path), images=files))
        print(json.dumps({"stage": "render", "camera": camera["uid"], "arms": list(ARMS)}), flush=True)
    write_json(output / "renderings.json", dict(complete=True, actual_gaussian_rasterization=True,
        color_policy="stable_source_UID_all_arms; unassigned_gray; no_GT_color_matching",
        camera_policy="four_frozen_H_overviews_plus_post_evaluation_geometric_degradation_views; same_camera_all_arms",
        records=records))
    return records


def render_change_regions(renderer, cameras, grid, identities, evaluation, sid, base):
    """Evaluation-only changes on the same four frozen overview cameras."""
    import torch
    from gaussian_renderer import render
    from .change_regions import iter_change_color_jobs

    output = base / 'renderings' / sid / 'change-regions'
    output.mkdir(parents=True, exist_ok=True)
    records = []
    for job in iter_change_color_jobs(base, sid, grid, identities, evaluation):
        color = torch.tensor(job['colors'], dtype=torch.float32, device='cuda') / 255.
        files = []
        for camera in cameras:
            path = output / slug(job['key']) / (camera['image_name'] + '.png')
            path.parent.mkdir(parents=True, exist_ok=True)
            native, _ = native_camera(camera)
            with torch.no_grad():
                rendered = render(native, renderer.gaussians, renderer.pipeline, renderer.background,
                                  override_color=color)['render'].clamp(0, 1)
            pixels = (rendered.permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
            Image.fromarray(pixels).save(path)
            files.append(dict(camera_uid=camera['uid'], image=str(path)))
            del native, rendered
        del color
        records.append(dict(key=job['key'], title=job['title'], metadata=job['metadata'], images=files))
        print('render-change', sid, job['key'], flush=True)
    write_json(output / 'renderings.json', dict(complete=True, actual_gaussian_rasterization=True,
        scene_id=sid, camera_uids=[camera['uid'] for camera in cameras], records=records))


def render_all(manifest_path):
    """Explicit GPU stage. The root supervisor, never the report builder, calls it."""
    import torch
    from types import SimpleNamespace
    from plyfile import PlyData
    from scene.gaussian_model import GaussianModel
    from category_priors.object_verification.frozen_scene import infer_sh_degree

    manifest_path = Path(manifest_path).resolve()
    manifest, specs, grid, identities, _ = load_completed_grid(manifest_path)
    base = manifest_path.parent
    evaluation = read_json(base / 'evaluation' / 'evaluation.json')
    if evaluation.get('complete') is not True:
        raise RuntimeError('Complete evaluation before choosing evaluation-only degradation render cameras')
    construction = {view for source in read_json(base / 'sources.json')['sources'] for view in source.get('views', [])}
    for sid in SCENES:
        spec = specs[sid]
        ply_path = resolve(base, spec["gaussian_ply"])
        xyz = load_xyz(ply_path)
        cameras = load_cameras(spec, base)
        requested = spec.get("report_camera_uids")
        if not requested or len(requested) != 4 or len(set(requested)) != 4:
            raise ValueError(f"Expected four distinct frozen diagnostic H report cameras for {sid}")
        by_uid = {camera["uid"]: camera for camera in cameras}
        if set(requested) - set(by_uid):
            raise ValueError(f"Unknown fixed report cameras for {sid}: {set(requested) - set(by_uid)}")
        chosen = {uid: by_uid[uid] for uid in requested}
        choices = evaluation_render_choices(base, sid, xyz, cameras, grid, identities, evaluation)
        for entry in choices['gt'] + choices['predictions']:
            if entry.get('camera_uid'):
                chosen[entry['camera_uid']] = by_uid[entry['camera_uid']]
        for camera in chosen.values():
            camera['report_role'] = ('diagnostic_heldout_H' if camera['uid'] in spec.get('heldout_camera_uids', requested)
                                     else 'construction_view' if camera['uid'] in construction else 'other_registered_view')
            camera['evaluation_only_camera_choice'] = camera['uid'] not in requested
        write_json(base / 'renderings' / sid / 'evaluation_views.json', choices)
        sh_degree = infer_sh_degree(PlyData.read(str(ply_path), mmap=True)["vertex"].data.dtype.names)
        gaussians = GaussianModel(sh_degree)
        gaussians.load_ply(str(ply_path))
        if not np.array_equal(gaussians.get_xyz.detach().cpu().numpy(), xyz):
            raise ValueError("Native Gaussian loading changed original point order")
        for value in vars(gaussians).values():
            if isinstance(value, torch.Tensor) and value.is_leaf:
                value.requires_grad_(False)
        renderer = SimpleNamespace(gaussians=gaussians,
            pipeline=SimpleNamespace(convert_SHs_python=False, compute_cov3D_python=False, debug=False),
            background=torch.zeros(3, device="cuda"))
        render_scene(renderer, list(chosen.values()), {arm: grid[arm][sid] for arm in ARMS},
                     {arm: identities[arm][sid] for arm in ARMS}, base / "renderings" / sid)
        render_change_regions(renderer, [by_uid[uid] for uid in requested],
            {arm: grid[arm][sid] for arm in ARMS}, {arm: identities[arm][sid] for arm in ARMS},
            evaluation, sid, base)
        del renderer, gaussians
        torch.cuda.empty_cache()


def evaluation_render_choices(base, sid, xyz, cameras, grid, identities, evaluation):
    """Select visualization cameras after evaluation; never write predictions."""
    rows = load_csv(base / 'evaluation' / 'all_degradations.csv')
    targets = {(row['domain'], int(row['instance_id'])) for row in rows if row['scene_id'] == sid}
    members = evaluation_gt_members(evaluation, sid)
    gt_rows = []
    for domain, identifier in sorted(targets):
        indices = members[(domain, identifier)]
        camera, score = best_camera(cameras, xyz[indices])
        gt_rows.append(dict(domain=domain, instance_id=identifier, camera_uid=camera['uid'] if score > 0 else None,
            projected_score=score, mapped_gaussians=len(indices),
            status='projected_support_may_be_occluded' if score > 0 else 'no_projection_in_any_registered_camera'))
    lookup = {arm: {row['uid']: row['slot_id'] for row in identities[arm][sid]} for arm in ARMS}
    groups = {}
    for row in load_csv(base / 'evaluation' / 'false_positive_changes.csv'):
        if row['scene_id'] == sid and row['state'] == 'new':
            groups.setdefault(row['uid'], set()).add((row['arm'], int(row['prediction_id'])))
    path = base / 'evaluation' / 'perprediction_degradations.csv'
    if path.is_file():
        for row in load_csv(path):
            if row['scene_id'] != sid:
                continue
            for prefix in ('baseline', 'updated'):
                arm = row[prefix]
                if str(row.get(prefix + '_present', '')).lower() == 'true' and row['uid'] in lookup[arm]:
                    groups.setdefault(row['uid'], set()).add((arm, lookup[arm][row['uid']]))
    prediction_rows = []
    for uid, observations in sorted(groups.items()):
        pieces = [np.flatnonzero(grid[arm][sid].instance_ids.numpy() == pid) for arm, pid in sorted(observations)]
        indices = np.unique(np.concatenate(pieces)) if pieces else np.empty(0, np.int64)
        camera, score = best_camera(cameras, xyz[indices])
        prediction_rows.append(dict(uid=uid, camera_uid=camera['uid'] if score > 0 else None, projected_score=score,
            gaussian_count=len(indices), arm_slots=[list(pair) for pair in sorted(observations)],
            status='projected_support_may_be_occluded' if score > 0 else 'no_projection_in_any_registered_camera'))
    return dict(scene_id=sid, policy='evaluation_only_camera_choice_after_prediction_and_metric_freeze',
        input_camera_domain='all_registered_original_cameras', gt=gt_rows, predictions=prediction_rows,
        caveat='Projection visibility is geometric and does not establish lack of occlusion; no prediction or score is changed')


def panel(images, captions, path, title, *, box=None, width=480):
    source = [Image.open(item).convert("RGB") for item in images]
    height = round(source[0].height * width / source[0].width)
    rows = 2 if box is not None else 1
    canvas = Image.new("RGB", (width * len(source), 55 + rows * (height + 30)), "#fafafa")
    draw = ImageDraw.Draw(canvas)
    draw.text((10, 10), title, fill="#111111")
    for index, (image, caption) in enumerate(zip(source, captions)):
        overview = image.copy()
        if box:
            ImageDraw.Draw(overview).rectangle(box, outline="#ffde00", width=max(2, image.width // 450))
        canvas.paste(overview.resize((width, height)), (index * width, 85))
        draw.text((index * width + 8, 62), caption, fill="#111111")
        if box:
            crop = image.crop(box)
            crop.thumbnail((width, height))
            canvas.paste(crop, (index * width + (width - crop.width) // 2, 85 + height + 30))
            draw.text((index * width + 8, 90 + height), "Same 3D render, common crop", fill="#111111")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path, quality=90)


def crop_box(camera, points):
    if not len(points):
        return None
    xy, inside = project(camera, sampled(points, 8192))
    if not inside.any():
        return None
    lower = np.floor(xy[inside].min(0)).astype(int)
    upper = np.ceil(xy[inside].max(0)).astype(int)
    pad = np.maximum((upper - lower) * .18, 15).astype(int)
    lower = np.maximum(lower - pad, 0)
    upper = np.minimum(upper + pad + 1, [camera["width"], camera["height"]])
    return tuple(map(int, (*lower, *upper))) if (upper > lower).all() else None


def _relative(path, base):
    import os
    return Path(os.path.relpath(path, base)).as_posix()


def _html_table(rows, keys, *, output=None):
    parts = ["<table><thead><tr>" + "".join(f"<th>{html.escape(key)}</th>" for key in keys) + "</tr></thead><tbody>"]
    for row in rows:
        cells = []
        for key in keys:
            value = row.get(key, '')
            content = (_artifact_link(value, output) if output is not None and value and (key.endswith('_path') or key == 'path')
                       else html.escape(str(value)))
            cells.append(f'<td>{content}</td>')
        parts.append('<tr>' + ''.join(cells) + '</tr>')
    return ''.join(parts) + '</tbody></table>'


def _optional_json(path):
    """Keep missing/invalid inference artifacts visible in diagnostic tables."""
    path = Path(path)
    if not path.is_file():
        return dict(status='missing', report_error='Missing artifact: ' + str(path))
    try:
        value = read_json(path)
        if not isinstance(value, dict):
            raise ValueError('Expected a JSON object')
        return value
    except (ValueError, UnicodeError) as error:
        return dict(status='invalid_local_json', report_error=f'{type(error).__name__}: {error}')


def _compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'))


def _artifact_link(path, output, label=None):
    if not path:
        return ''
    path = Path(path)
    name = html.escape(label or path.name)
    if not path.is_file():
        return name + ' (missing)'
    return f"<a href='{html.escape(_relative(path, output))}'>{name}</a>"


def classification_diagnostics(evaluation, identities, objects):
    """Post-freeze class comparisons on the recorded geometric assignment only.

    These are diagnostic matches, not verified physical identities. Low-IoU,
    unknown/unmapped, unmatched and unexported objects remain explicit rows.
    """
    vocab = read_json(Path(__file__).resolve().parents[2] / 'category_priors' /
                      'joint_instance' / 'scannet200.json')['class_names']
    name = lambda index: vocab[index] if 0 <= index < len(vocab) else None
    rows = []
    for domain_name, domain in evaluation['domains'].items():
        for arm, condition in domain['conditions'].items():
            for sid, report in condition['scenes'].items():
                matched = {int(row['prediction_id']): row for row in report['instances'] if row['prediction_id']}
                seen = set()
                for identity in identities[arm][sid]:
                    seen.add(identity['uid'])
                    gt = matched.get(identity['slot_id'])
                    predicted_class = int(identity['class_id'])
                    expected_class = int(gt['class_id']) if gt else None
                    status = ('unmatched' if gt is None else 'unknown_gt_class' if expected_class < 0 else
                              'unknown_or_unmapped_prediction_class' if predicted_class < 0 else
                              'class_agrees' if predicted_class == expected_class else 'class_disagrees')
                    rows.append(dict(domain=domain_name, arm=arm, scene_id=sid, uid=identity['uid'],
                        slot_id=identity['slot_id'], export_id=identity['export_id'],
                        source_class=identity['source_class'], prediction_class_id=predicted_class,
                        prediction_class=name(predicted_class), gt_instance_id=gt['instance_id'] if gt else None,
                        gt_class_id=expected_class, gt_class=name(expected_class) if expected_class is not None else None,
                        matched_iou=gt['iou'] if gt else None, confidence=identity['score'],
                        gaussian_count=identity['gaussian_count'], status=status,
                        match_basis='post_freeze_max_sum_IoU_one_to_one_diagnostic_not_identity_ground_truth'))
                for gt in report['instances']:
                    if not gt['prediction_id']:
                        rows.append(dict(domain=domain_name, arm=arm, scene_id=sid, uid=None, slot_id=0,
                            export_id=None, source_class=None, prediction_class_id=None, prediction_class=None,
                            gt_instance_id=gt['instance_id'], gt_class_id=gt['class_id'],
                            gt_class=name(gt['class_id']), matched_iou=0., confidence=None, gaussian_count=0,
                            status='unmatched_gt_not_a_classification_error',
                            match_basis='post_freeze_max_sum_IoU_one_to_one_diagnostic_not_identity_ground_truth'))
                if arm in NEW_ARMS:
                    for obj in objects:
                        if obj['scene_id'] == sid and obj['uid'] not in seen:
                            rows.append(dict(domain=domain_name, arm=arm, scene_id=sid, uid=obj['uid'],
                                slot_id=None, export_id=None, source_class=obj.get('class'), prediction_class_id=None,
                                prediction_class=None, gt_instance_id=None, gt_class_id=None, gt_class=None,
                                matched_iou=None, confidence=obj.get('score'), gaussian_count=0, status='not_exported',
                                match_basis='no_prediction_slot_no_identity_inference'))
    return rows


def degradation_uids(base, evaluation, identities, objects, source_to_uid):
    """Retain both max-IoU and threshold-recall assignments for every loss."""
    by_uid = {obj['uid']: obj for obj in objects}
    slots = {arm: {sid: {row['slot_id']: row['uid'] for row in rows}
                   for sid, rows in scenes.items()} for arm, scenes in identities.items()}
    records = {arm: {sid: {row['uid']: row for row in rows}
                    for sid, rows in scenes.items()} for arm, scenes in identities.items()}
    affected, references, metadata_cache = {}, [], {}

    def add(sid, uid, arm, reason, **extra):
        resolved = {uid} if uid in by_uid else {source_to_uid[uid]} if uid in source_to_uid else set()
        provenance = 'stable_uid' if resolved else 'unmapped_historical_uid'
        if arm in records and uid in records[arm].get(sid, {}):
            if (arm, sid) not in metadata_cache:
                metadata_cache[(arm, sid)] = read_json(base / 'scenes' / arm / sid / 'scene.json').get('instances', {})
            export_id = records[arm][sid][uid]['export_id']
            metadata = metadata_cache[(arm, sid)].get(str(export_id), {})
            lineage = [value for field in ('source_uids', 'aliases')
                       if isinstance(metadata.get(field), (list, tuple)) for value in metadata[field]]
            lineage_resolved = False
            for source in lineage:
                if isinstance(source, str):
                    target = source if source in by_uid else source_to_uid.get(source)
                    if target:
                        resolved.add(target)
                        lineage_resolved = True
            if lineage_resolved:
                provenance = 'explicit_source_uids_or_aliases; may_be_one_to_many_not_verified_identity'
        for target in sorted(resolved or {uid}):
            row = dict(scene_id=sid, uid=uid, object_uid=target, arm=arm, reason=reason,
                       provenance=provenance, **extra)
            references.append(row)
            affected.setdefault(target, []).append(row)

    for row in load_csv(base / 'evaluation' / 'all_degradations.csv'):
        sid, gt = row['scene_id'], int(row['instance_id'])
        for arm, field in ((row['baseline'], 'baseline_prediction_id'), (row['updated'], 'updated_prediction_id')):
            candidates = {int(row[field]): 'max_sum_IoU_assignment'}
            report = evaluation['domains'][row['domain']]['conditions'][arm]['scenes'][sid]
            threshold = report['thresholds']['0.5']
            threshold_matches = dict(zip(threshold['matched_gt_instance_ids'], threshold['matched_prediction_ids']))
            if gt in threshold_matches:
                candidates[int(threshold_matches[gt])] = 'recall50_assignment'
            for pid, match in candidates.items():
                if pid:
                    uid = slots[arm][sid].get(pid, f'{sid}:unresolved:{arm}:{pid}')
                    add(sid, uid, arm, 'GT_degradation', domain=row['domain'], comparison=row['comparison'],
                        gt_instance_id=gt, prediction_id=pid, assignment=match, delta_iou=row['delta_iou'])
    for row in load_csv(base / 'evaluation' / 'false_positive_changes.csv'):
        if row['state'] == 'new':
            add(row['scene_id'], row['uid'], row['arm'], 'new_false_positive_50', domain=row['domain'],
                comparison=row['comparison'], prediction_id=int(row['prediction_id']))
    prediction_degradations = base / 'evaluation' / 'perprediction_degradations.csv'
    if prediction_degradations.is_file():
        for row in load_csv(prediction_degradations):
            for prefix in ('baseline', 'updated'):
                if str(row.get(prefix + '_present', '')).lower() != 'true':
                    continue
                add(row['scene_id'], row['uid'], row[prefix], 'prediction_degradation', domain=row['domain'],
                    comparison=row['comparison'], delta_best_iou=row.get('delta_best_iou'),
                    pairing_note='reported_UID_pair; absent_side_remains_missing_not_identity_inferred')
    # No-view objects are listed even when they have never obtained an exported
    # slot and consequently cannot appear in a per-prediction degradation file.
    for obj in objects:
        if not obj.get('views'):
            add(obj['scene_id'], obj['uid'], None, 'no_frozen_construction_view')
    return affected, references


def _boundary_image(rgb, arrays):
    image = np.asarray(rgb, np.uint8).copy()
    for name, color in (('target', (35, 220, 120)), ('external', (255, 75, 75)), ('conflict', (255, 220, 30))):
        mask = np.asarray(arrays.get(name, np.zeros(rgb.shape[:2], bool)), bool)
        if mask.shape != rgb.shape[:2]:
            raise ValueError('Diagnostic mask differs from the original RGB dimensions')
        padded = np.pad(mask, 1)
        interior = (padded[1:-1, 1:-1] & padded[:-2, 1:-1] & padded[2:, 1:-1]
                    & padded[1:-1, :-2] & padded[1:-1, 2:])
        image[mask & ~interior] = color
    return Image.fromarray(image)


def _point_image(rgb, result):
    image = Image.fromarray(rgb).copy()
    draw = ImageDraw.Draw(image)
    points = result.get('point_coords', result.get('points', [])) or []
    labels = result.get('point_labels', []) or []
    radius = max(4, round(image.width / 220))
    for index, (point, label) in enumerate(zip(points, labels), 1):
        x, y = point
        color = '#16e57f' if label == 1 else '#ff4646'
        draw.ellipse((x-radius, y-radius, x+radius, y+radius), fill=color, outline='black', width=2)
        draw.text((x+radius+1, y-radius), str(index) + ('+' if label == 1 else '-'), fill=color, stroke_width=1, stroke_fill='black')
    return image


def mechanism_panel(base, output, obj, camera_uid, relation_by_key):
    """One fixed preselected construction camera, all five arms, no GT crop."""
    camera = next(view for view in obj['views'] if view['camera_uid'] == camera_uid)
    bootstrap = _optional_json(view_folder(base, 'bootstrap', camera['source_uid'], camera_uid) / 'regions.json')
    image_path = bootstrap.get('image_path')
    if not image_path or not runtime_path(image_path).is_file():
        return None, [], 'missing_original_RGB'
    with Image.open(runtime_path(image_path)) as opened:
        rgb = np.asarray(opened.convert('RGB'))
    width = 390
    height = max(1, round(rgb.shape[0] * width / rgb.shape[1]))
    canvas = Image.new('RGB', (4 * width, 76 + len(NEW_ARMS) * (height + 34)), '#f5f5f2')
    draw = ImageDraw.Draw(canvas)
    draw.text((10, 8), obj['uid'] + ' / fixed first construction view ' + camera_uid, fill='black')
    draw.text((10, 30), '2D mechanism diagnosis only; green=target/positive, red=external/negative, yellow=conflict', fill='black')
    states, trace = {}, []
    for index, arm in enumerate(NEW_ARMS):
        inventory = arm if arm in ('A', 'B') else 'C'
        observation_folder = view_folder(base, 'observations/' + inventory, obj['uid'], camera_uid)
        refined_folder = view_folder(base, 'refined/' + arm, obj['uid'], camera_uid)
        result = _optional_json(refined_folder / 'result.json')
        row = dict(relation_by_key.get((obj['uid'], arm, camera_uid), {}))
        row.update(selected_camera_policy='objects.views[0]_frozen_before_inference_no_GT_view_selection',
                   panel_error=None, final_2d_status=result.get('status'))
        images = [Image.fromarray(rgb)]
        try:
            metadata, masks = load_regions(observation_folder)
            images.append(marked_image(rgb, masks, metadata['regions'], metadata.get('anchor_xy')))
        except (OSError, ValueError, KeyError) as error:
            row['panel_error'] = f'Observation: {type(error).__name__}: {error}'
            images.append(Image.fromarray(rgb))
        try:
            images.append(_point_image(rgb, result))
            with np.load(refined_folder / 'masks.npz', allow_pickle=False) as archive:
                arrays = {key: archive[key].astype(bool) for key in ('target', 'external', 'conflict')}
            images.append(_boundary_image(rgb, arrays))
            states[arm] = arrays
        except (OSError, ValueError, KeyError, TypeError) as error:
            row['panel_error'] = (row['panel_error'] or '') + f' Refinement: {type(error).__name__}: {error}'
            while len(images) < 4:
                images.append(Image.fromarray(rgb))
        y = 76 + index * (height + 34)
        captions = [f'{arm}: original RGB', f'{arm}: numbered regions ({inventory} inventory)',
                    f'{arm}: actual selected points', f'{arm}: final 2D boundary ({result.get("status", "missing")})']
        for column, (image, caption) in enumerate(zip(images, captions)):
            draw.text((column * width + 5, y), caption, fill='black')
            canvas.paste(image.resize((width, height)), (column * width, y + 26))
        trace.append(row)
    path = output / 'mechanisms' / (slug(obj['uid']) + '.jpg')
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path, quality=91)
    changes = {}
    for first, second in (('C', 'D'), ('D', 'E')):
        if first in states and second in states:
            changes[first + '_to_' + second] = {
                key + '_pixel_changes': int(np.count_nonzero(states[first][key] != states[second][key]))
                for key in ('target', 'external', 'conflict')}
    return path, trace, changes


def collect_failure_diagnostics(base, output, evaluation, identities):
    """Read every frozen source/object and trace, including non-exported ones."""
    if read_json(base / 'manifest.json').get('predictions_complete') is not True or evaluation.get('complete') is not True:
        raise RuntimeError('Diagnostic reports require complete predictions and evaluation')
    sources_data = read_json(base / 'sources.json')
    objects_data = read_json(base / 'objects.json')
    sources, objects = sources_data['sources'], objects_data['objects']
    source_to_uid = objects_data['source_to_uid']
    source_rows, source_view_rows, object_rows, relation_rows, writeback_rows, scene_writebacks = [], [], [], [], [], []
    by_export = {arm: {sid: {row['uid']: row for row in entries} for sid, entries in scenes.items()}
                 for arm, scenes in identities.items()}
    writebacks = {}
    for sid in SCENES:
        for arm in NEW_ARMS:
            path = base / 'scenes' / arm / sid / 'writeback.json'
            writebacks[(sid, arm)] = _optional_json(path)
            scene_writebacks.append(dict(scene_id=sid, arm=arm, path=str(path),
                status='complete' if 'summary' in writebacks[(sid, arm)] else writebacks[(sid, arm)].get('status'),
                **writebacks[(sid, arm)].get('summary', {})))
    for source in sources:
        views = source.get('views', [])
        source_rows.append(dict(scene_id=source['scene_id'], source_uid=source['uid'], kind=source['kind'],
            object_uid=source_to_uid.get(source['uid']), status=source.get('status'), view_count=len(views),
            no_observation=not views, single_view=len(views) == 1, cameras=_compact(views),
            member_count=source.get('member_count'), anchor_count=source.get('anchor_count'),
            missing_contributor_camera_uids=_compact(source.get('missing_contributor_camera_uids', []))))
        for camera in views:
            bootstrap_path = view_folder(base, 'bootstrap', source['uid'], camera) / 'regions.json'
            common_path = view_folder(base, 'common', source['uid'], camera) / 'judgement.json'
            bootstrap, common = _optional_json(bootstrap_path), _optional_json(common_path)
            source_view_rows.append(dict(scene_id=source['scene_id'], source_uid=source['uid'], camera_uid=camera,
                object_uid=source_to_uid.get(source['uid']), anchor_status=source.get('view_inputs', {}).get(camera, {}).get('status'),
                anchor_xy=_compact(bootstrap.get('anchor_xy')), bootstrap_status=bootstrap.get('status'),
                bootstrap_regions=len(bootstrap.get('regions', [])), common_status=common.get('status'),
                valid_whole_region=common.get('valid_whole_region'), generic_prompt_count=len(common.get('generic_prompts', [])),
                common_parse_error=common.get('parse_error'), bootstrap_path=str(bootstrap_path), common_path=str(common_path)))
    for obj in objects:
        uid, sid, views = obj['uid'], obj['scene_id'], obj.get('views', [])
        object_rows.append(dict(scene_id=sid, uid=uid, source_uids=_compact(obj['source_uids']),
            source_count=len(obj['source_uids']), identity_status=obj.get('status'), eligible=obj.get('eligible'),
            view_count=len(views), whole_view_count=len(obj.get('whole_views', [])), no_observation=not views,
            single_view=len(views) == 1, automatic_class=obj.get('class'), score=obj.get('score'),
            cameras=_compact([view['camera_uid'] for view in views])))
        for arm in NEW_ARMS:
            members_path = base / 'members' / arm / sid / slug(uid) / 'result.json'
            members = _optional_json(members_path)
            writeback = writebacks[(sid, arm)].get('objects', {}).get(uid, {})
            prediction = by_export[arm][sid].get(uid)
            writeback_rows.append(dict(scene_id=sid, uid=uid, arm=arm, source_uids=_compact(obj['source_uids']),
                view_count=len(views), identity_status=obj.get('status'), automatic_class=obj.get('class'),
                membership_status=members.get('status'), failed_view_count=members.get('failed_view_count'),
                membership_view_traces=_compact(members.get('views', [])),
                g2_target_count=members.get('target_count'), g2_external_count=members.get('external_count'),
                g2_conflict_count=members.get('conflict_count'), members_path=str(members_path),
                writeback_path=str(base / 'scenes' / arm / sid / 'writeback.json'),
                writeback_status='complete' if writeback else 'missing',
                **{key: writeback.get(key) for key in ('old_count', 'confirmed_target_count', 'confirmed_external_count',
                    'local_conflict_count', 'requested_release_count', 'contested_target_count', 'final_count', 'export_id')},
                exported_gaussian_count=prediction['gaussian_count'] if prediction else 0,
                export_status='exported' if prediction else 'not_exported_empty' if writeback.get('final_count') == 0 else 'not_exported_unresolved',
                count_note='requested_release_is_not_actual_deletion; object_contested_counts_are_not_additive_unique_scene_counts'))
        for view in views or [None]:
            camera = view['camera_uid'] if view else None
            inventories = {}
            for arm in NEW_ARMS:
                inventory = arm if arm in ('A', 'B') else 'C'
                row = dict(scene_id=sid, uid=uid, arm=arm, camera_uid=camera, inventory=inventory,
                    relation_status='no_frozen_view', parse_error=None, invalid_relation_values='[]',
                    contradictory_region_ids='[]', unknown_region_count=None, target_region_ids='[]', external_region_ids='[]',
                    observation_status='no_frozen_view', region_count=0, refined_status='no_frozen_view',
                    original_relation_conflict_pixels=None, final_refinement_conflict_pixels=None,
                    target_pixels=None, external_pixels=None, positive_points=0, negative_points=0,
                    points='[]', point_labels='[]', semantic_relation_correctness='unknown',
                    raw_and_validated_path=None, observation_path=None, refinement_path=None, issues='[]', report_error=None)
                if camera is not None:
                    observation_folder = view_folder(base, 'observations/' + inventory, uid, camera)
                    if inventory not in inventories:
                        try:
                            inventories[inventory] = (*load_regions(observation_folder), None)
                        except (OSError, ValueError, KeyError) as error:
                            inventories[inventory] = (_optional_json(observation_folder / 'regions.json'), None,
                                f'{type(error).__name__}: {error}')
                    observation, masks, mask_error = inventories[inventory]
                    relation_path = view_folder(base, 'relations/' + arm, uid, camera) / 'judgement.json'
                    refined_folder = view_folder(base, 'refined/' + arm, uid, camera)
                    relation, refined = _optional_json(relation_path), _optional_json(refined_folder / 'result.json')
                    validated = relation.get('validated') if isinstance(relation.get('validated'), dict) else {}
                    targets = validated.get('target_regions', [])
                    external = validated.get('external_regions', []) + validated.get('other_instance_regions', [])
                    issues = []
                    if relation.get('status') != 'ok':
                        issues.append('relation_' + str(relation.get('status', 'unknown')))
                    if relation.get('parse_error'):
                        issues.append('json_parse_error')
                    if validated.get('invalid'):
                        issues.append('invalid_relation_values')
                    if validated.get('contradictory_region_ids'):
                        issues.append('contradictory_region_roles')
                    row.update(relation_status=relation.get('status'), parse_error=relation.get('parse_error'),
                        reached_token_limit=relation.get('reached_token_limit'), invalid_relation_values=_compact(validated.get('invalid', [])),
                        contradictory_region_ids=_compact(validated.get('contradictory_region_ids', [])),
                        target_region_ids=_compact(targets), external_region_ids=_compact(external),
                        unknown_region_count=len(validated.get('unknown_regions', [])),
                        observation_status=observation.get('status'), region_count=len(observation.get('regions', [])),
                        refined_status=refined.get('status'), raw_and_validated_path=str(relation_path),
                        observation_path=str(observation_folder / 'regions.json'), refinement_path=str(refined_folder / 'result.json'),
                        report_error=mask_error,
                        semantic_relation_correctness='pending_visual_review' if targets or external else 'unknown')
                    points = refined.get('point_coords', refined.get('points', [])) or []
                    labels = refined.get('point_labels', []) or []
                    row.update(points=_compact(points), point_labels=_compact(labels),
                               positive_points=labels.count(1), negative_points=labels.count(0))
                    if masks is not None:
                        try:
                            target_mask = np.any(masks[np.asarray(targets, int)-1], axis=0) if targets else np.zeros(masks.shape[1:], bool)
                            external_mask = np.any(masks[np.asarray(external, int)-1], axis=0) if external else np.zeros(masks.shape[1:], bool)
                            row['original_relation_conflict_pixels'] = int(np.count_nonzero(target_mask & external_mask))
                        except (ValueError, IndexError) as error:
                            row['report_error'] = f'Relation masks: {type(error).__name__}: {error}'
                    try:
                        with np.load(refined_folder / 'masks.npz', allow_pickle=False) as archive:
                            row.update(target_pixels=int(np.count_nonzero(archive['target'])),
                                external_pixels=int(np.count_nonzero(archive['external'])),
                                final_refinement_conflict_pixels=int(np.count_nonzero(archive['conflict'])))
                    except (OSError, ValueError, KeyError) as error:
                        row['report_error'] = (row['report_error'] or '') + f' Refinement masks: {type(error).__name__}: {error}'
                    if row['original_relation_conflict_pixels']:
                        issues.append('original_relation_pixel_conflict')
                    if row['final_refinement_conflict_pixels']:
                        issues.append('final_refinement_pixel_conflict')
                    if refined.get('status') in ('failed', 'missing', 'invalid_local_json'):
                        issues.append('refinement_' + refined['status'])
                    if row['report_error']:
                        issues.append('missing_or_invalid_diagnostic_artifact')
                    row['issues'] = _compact(issues)
                relation_rows.append(row)
    classifications = classification_diagnostics(evaluation, identities, objects)
    tables = {'source_observation_status.csv': source_rows, 'source_view_status.csv': source_view_rows,
        'object_observation_status.csv': object_rows, 'classification_diagnostics.csv': classifications,
        'classification_disagreements.csv': [row for row in classifications if row['status'] == 'class_disagrees'],
        'relation_output_diagnostics.csv': relation_rows,
        'relation_output_issues.csv': [row for row in relation_rows if row['issues'] != '[]'],
        'object_membership_writeback.csv': writeback_rows,
        'writeback_conflicts.csv': [row for row in writeback_rows if (row.get('local_conflict_count') or 0) > 0 or (row.get('contested_target_count') or 0) > 0],
        'scene_writeback_summary.csv': scene_writebacks}
    for filename, rows in tables.items():
        write_csv(output / 'diagnostics' / filename, rows)
    summary = dict(source_count=len(sources), c0_count=sum(source['kind'] == 'C0' for source in sources),
        object_count=len(objects), sources_without_views=sum(not source.get('views') for source in sources),
        single_view_sources=sum(len(source.get('views', [])) == 1 for source in sources),
        objects_without_views=sum(not obj.get('views') for obj in objects),
        single_view_objects=sum(len(obj.get('views', [])) == 1 for obj in objects),
        classification_disagreement_rows=len(tables['classification_disagreements.csv']),
        relation_rows=len(relation_rows), relation_issue_rows=len(tables['relation_output_issues.csv']),
        writeback_conflict_rows=len(tables['writeback_conflicts.csv']),
        semantic_relation_review='unknown_or_pending_visual_review_not_validated_by_JSON_syntax',
        classification_scope='paired_geometric_assignment_not_identity_truth; no_posthoc_class_correction',
        files={name: str(output / 'diagnostics' / name) for name in tables})
    write_json(output / 'diagnostics' / 'summary.json', summary)
    return dict(summary=summary, tables=tables, objects=objects, source_to_uid=source_to_uid,
                relations=relation_rows, writebacks=writeback_rows, classifications=classifications)


def write_diagnostic_pages(base, output, evaluation, identities, diagnostics):
    """Attach all failure rows and fixed-camera evidence chains to the report."""
    affected, references = degradation_uids(base, evaluation, identities,
        diagnostics['objects'], diagnostics['source_to_uid'])
    write_csv(output / 'diagnostics' / 'degradation_uid_references.csv', references)
    objects = {obj['uid']: obj for obj in diagnostics['objects']}
    relations = {(row['uid'], row['arm'], row['camera_uid']): row for row in diagnostics['relations']}
    writebacks = {(row['uid'], row['arm']): row for row in diagnostics['writebacks']}
    style = ("<style>body{margin:30px;font:15px/1.5 system-ui;color:#192521;background:#f5f5f2}"
             "table{border-collapse:collapse;margin:16px 0;background:white}td,th{border:1px solid #ccd4ce;padding:6px 9px}"
             "img{max-width:100%;height:auto}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:white;padding:12px}"
             "a{color:#006853}details{margin:15px 0}</style>")
    mechanism_rows, chain_rows = [], []
    for uid, reasons in sorted(affected.items()):
        obj = objects.get(uid)
        camera = obj['views'][0]['camera_uid'] if obj and obj.get('views') else None
        image_path, traces, changes = None, [], {}
        status = 'unmapped_historical_uid' if obj is None else 'no_frozen_construction_view' if camera is None else 'pending'
        if camera is not None:
            image_path, traces, changes = mechanism_panel(base, output, obj, camera, relations)
            status = 'available_2d_diagnostic' if image_path else str(changes)
        trace_by_arm = {row['arm']: row for row in traces}
        combined_rows = []
        for arm in NEW_ARMS:
            row = dict(writebacks.get((uid, arm), dict(uid=uid, arm=arm, writeback_status='not_in_new_object_pool')))
            row.update(trace_by_arm.get(arm, relations.get((uid, arm, camera), {})))
            row.update(mechanism_uid=uid, selected_camera_uid=camera, panel_status=status)
            chain_rows.append(row)
            combined_rows.append(row)
        page = output / 'mechanisms' / (slug(uid) + '.html')
        page.parent.mkdir(parents=True, exist_ok=True)
        body = ["<!doctype html><html lang='zh'><meta charset='utf-8'>", style,
            '<title>' + html.escape(uid) + '</title><h1>' + html.escape(uid) + '</h1>',
            "<p><a href='../index.html'>返回三维主结果</a>。本页为构造照片上的二维作用链诊断，不能替代三维分割成绩。</p>",
            '<p>视角规则：冻结 objects.views 的第一张；不按评价好坏选图，也不裁出有利部分。状态：' + html.escape(status) + '</p>',
            '<p>关系语义正确性：<strong>pending_visual_review / unknown</strong>。JSON能解析、编号合法与语义判断正确是不同的问题。</p>',
            '<p>' + _artifact_link(base / 'objects.json', page.parent, '冻结对象/类别/视角') + ' · ' +
            _artifact_link(base / 'sources.json', page.parent, '全部原始来源') + '</p>']
        if image_path:
            body.append("<img src='" + html.escape(_relative(image_path, page.parent)) + "'>")
        body.extend(['<h2>退化或缺观察记录</h2>',
            _html_table(reasons, ['domain', 'comparison', 'uid', 'arm', 'reason', 'gt_instance_id', 'prediction_id', 'assignment', 'provenance']),
            '<h2>关系 → 实际点提示 → 最终二维掩码</h2>',
            _html_table(combined_rows, ['arm', 'inventory', 'relation_status', 'target_region_ids', 'external_region_ids',
                'positive_points', 'negative_points', 'target_pixels', 'external_pixels',
                'original_relation_conflict_pixels', 'final_refinement_conflict_pixels', 'final_2d_status', 'semantic_relation_correctness']),
            '<h2>多视图G2成员 → 场景写回</h2>',
            '<p>这里的成员计数汇总该对象全部冻结构造视角；上图只展示固定第一张。G2正负计数均可能含冲突点，不能直接相加。requested_release_count是请求释放数；竞争可能恢复原归属，不能称为实际删除数。对象竞争数不能相加当成场景唯一点数。</p>',
            _html_table(combined_rows, ['arm', 'membership_status', 'g2_target_count', 'g2_external_count', 'g2_conflict_count',
                'old_count', 'requested_release_count', 'local_conflict_count', 'contested_target_count',
                'final_count', 'exported_gaussian_count', 'export_status', 'members_path', 'writeback_path'], output=page.parent),
            '<h2>同一C观察库存下的二维变化</h2><pre>' + html.escape(json.dumps(changes, ensure_ascii=False, indent=2)) + '</pre>'])
        relevant_uids = {uid, *[row['uid'] for row in reasons]}
        body.extend(['<h2>类别诊断匹配</h2><p>下面是类别无关几何匹配下的类别一致性；低IoU对应可能是错配，不是身份真值，也不能单独判定分类器错误。</p>',
            _html_table([row for row in diagnostics['classifications'] if row['uid'] in relevant_uids],
                ['domain', 'arm', 'uid', 'source_class', 'prediction_class', 'gt_instance_id', 'gt_class', 'matched_iou', 'status'])])
        for row in combined_rows:
            path = row.get('raw_and_validated_path')
            body.append('<details><summary>' + html.escape(row['arm']) + '：原始关系输出、验证后编号和实际提示</summary>')
            if path:
                body.append(_artifact_link(path, page.parent, '完整原始+validated输出'))
                raw = _optional_json(path)
                body.append('<pre>' + html.escape(json.dumps({key: raw.get(key) for key in
                    ('status', 'raw', 'parsed', 'parse_error', 'validated', 'reached_token_limit')}, ensure_ascii=False, indent=2)) + '</pre>')
            body.append('<pre>points=' + html.escape(str(row.get('points', '[]'))) + '\nlabels=' +
                        html.escape(str(row.get('point_labels', '[]'))) + '</pre></details>')
        body.append('</html>')
        page.write_text('\n'.join(body), encoding='utf-8')
        mechanism_rows.append(dict(uid=uid, scene_id=obj['scene_id'] if obj else reasons[0]['scene_id'],
            status=status, selected_camera_uid=camera, view_policy='first_frozen_construction_view',
            reason_count=len(reasons), image=str(image_path) if image_path else None,
            page_path=str(page), source_uids=_compact(obj['source_uids']) if obj else None))
    write_csv(output / 'diagnostics' / 'mechanism_index.csv', mechanism_rows)
    write_csv(output / 'diagnostics' / 'mechanism_chain.csv', chain_rows)
    diagnostics['summary'].update(mechanism_uid_count=len(mechanism_rows),
        mechanism_images=sum(bool(row['image']) for row in mechanism_rows),
        mechanism_unavailable=sum(not bool(row['image']) for row in mechanism_rows))
    for name in ('degradation_uid_references.csv', 'mechanism_index.csv', 'mechanism_chain.csv'):
        diagnostics['summary']['files'][name] = str(output / 'diagnostics' / name)
    write_json(output / 'diagnostics' / 'summary.json', diagnostics['summary'])
    report = ['<!doctype html><html lang="zh"><meta charset="utf-8"><title>全部失败与机制诊断</title>', style,
        "<h1>全部失败与机制诊断</h1><p><a href='../index.html'>返回三维主报告</a></p>",
        '<p>全量来源和冻结对象都是分母。无观察、单视角、未知类别、未导出对象与失败记录保留。下面的类别不一致基于几何诊断匹配；关系语义正确性仍待视觉核查，不能用JSON合法率代替。</p>',
        '<pre>' + html.escape(json.dumps({key: value for key, value in diagnostics['summary'].items() if key != 'files'}, ensure_ascii=False, indent=2)) + '</pre><ul>']
    for name, path in diagnostics['summary']['files'].items():
        report.append('<li>' + _artifact_link(path, output / 'diagnostics', name) + '</li>')
    tables = diagnostics['tables']
    report.extend(['</ul><h2>全部无观察及单视角来源</h2>',
        _html_table([row for row in tables['source_observation_status.csv'] if row['view_count'] <= 1],
            ['source_uid', 'kind', 'object_uid', 'status', 'view_count', 'member_count', 'cameras']),
        '<h2>全部无观察及单视角冻结对象</h2>',
        _html_table([row for row in tables['object_observation_status.csv'] if row['view_count'] <= 1],
            ['uid', 'source_uids', 'identity_status', 'view_count', 'whole_view_count', 'automatic_class', 'eligible']),
        '<h2>类别不一致：诊断匹配，不是身份真值</h2>',
        _html_table(tables['classification_disagreements.csv'],
            ['domain', 'arm', 'uid', 'source_class', 'prediction_class', 'gt_instance_id', 'gt_class', 'matched_iou']),
        '<h2>全部关系输出及掩码冲突记录</h2>',
        _html_table(tables['relation_output_issues.csv'], ['uid', 'arm', 'camera_uid', 'relation_status', 'issues',
            'original_relation_conflict_pixels', 'final_refinement_conflict_pixels', 'semantic_relation_correctness', 'raw_and_validated_path'], output=output / 'diagnostics'),
        '<h2>全部写回冲突对象</h2>',
        _html_table(tables['writeback_conflicts.csv'], ['uid', 'arm', 'local_conflict_count', 'contested_target_count',
            'old_count', 'requested_release_count', 'final_count', 'export_status', 'writeback_path'], output=output / 'diagnostics'),
        '<h2>所有退化涉及UID与无视角对象的作用链</h2>',
        _html_table(mechanism_rows, ['uid', 'status', 'selected_camera_uid', 'reason_count', 'page_path'], output=output / 'diagnostics'), '</html>'])
    (output / 'diagnostics' / 'index.html').write_text('\n'.join(report), encoding='utf-8')
    return mechanism_rows


def prediction_degradation_panels(base, output, xyz, grid, identities, renderings, view_choices):
    path = base / 'evaluation' / 'perprediction_degradations.csv'
    rows = load_csv(path) if path.is_file() else []
    lookup = {arm: {sid: {row['uid']: row['slot_id'] for row in records} for sid, records in scenes.items()}
              for arm, scenes in identities.items()}
    result = []
    for row in rows:
        sid, uid = row['scene_id'], row['uid']
        entry = dict(row, rendering_status='missing', image='')
        points = []
        for prefix in ('baseline', 'updated'):
            arm = row[prefix]
            if str(row.get(prefix + '_present', '')).lower() == 'true' and uid in lookup[arm][sid]:
                points.append(xyz[sid][grid[arm][sid].instance_ids.numpy() == lookup[arm][sid][uid]])
        union = np.concatenate(points) if points else np.empty((0, 3))
        available = renderings[sid]
        choice = next((item for item in view_choices[sid]['predictions'] if item['uid'] == uid), None)
        if choice is not None and choice.get('camera_uid') is None:
            entry['rendering_status'] = choice['status']
        elif available:
            if choice is not None:
                camera = next(item['camera'] for item in available if item['camera']['uid'] == choice['camera_uid'])
                score = choice['projected_score']
            else:
                camera, score = best_camera([item['camera'] for item in available], union)
            if score <= 0:
                entry['rendering_status'] = 'no_projection_in_available_render_cameras'
            else:
                record = next(item for item in available if item['camera']['uid'] == camera['uid'])
                target = output / 'prediction_degradations' / row['domain'] / row['comparison'] / (slug(uid) + '-' + row.get('presence', 'paired') + '.jpg')
                panel([record['rgb'], record['images'][row['baseline']], record['images'][row['updated']]],
                    ['Original RGB', row['baseline'] + ': rendered 3D instances', row['updated'] + ': rendered 3D instances'],
                    target, f"{uid} / {row['domain']} / {row['comparison']} / {row.get('degradation_reasons', '')}", box=crop_box(camera, union))
                entry.update(rendering_status='projected_support_may_be_occluded', image=str(target),
                    camera_uid=camera['uid'], camera_role=camera.get('report_role'),
                    camera_selection='evaluation_only_after_prediction_and_metric_freeze')
        result.append(entry)
    write_csv(output / 'all_prediction_degradations_with_images.csv', result)
    return result


def build_report(manifest_path, *, allow_missing_renders=False):
    manifest_path = Path(manifest_path).resolve()
    manifest, specs, grid, identities, _ = load_completed_grid(manifest_path)
    base = manifest_path.parent
    evaluation = read_json(base / "evaluation" / "evaluation.json")
    if evaluation.get("complete") is not True:
        raise RuntimeError("Evaluation must finish before report generation")
    output = base / "report"
    output.mkdir(parents=True, exist_ok=True)
    renderings, ply_files, scene_panels, xyz, view_choices, change_renderings = {}, [], [], {}, {}, {}
    for sid in SCENES:
        xyz[sid] = load_xyz(resolve(base, specs[sid]["gaussian_ply"]))
        rendering_file = base / "renderings" / sid / "renderings.json"
        rendering = read_json(rendering_file) if rendering_file.is_file() else {}
        if rendering and (rendering.get("complete") is not True or rendering.get("actual_gaussian_rasterization") is not True):
            raise ValueError(f"Incomplete or non-native rendering record: {rendering_file}")
        renderings[sid] = rendering.get("records", [])
        choices_path = base / 'renderings' / sid / 'evaluation_views.json'
        view_choices[sid] = read_json(choices_path) if choices_path.is_file() else dict(gt=[], predictions=[])
        if not renderings[sid] and not allow_missing_renders:
            raise RuntimeError(f"Actual Gaussian renders missing for {sid}; schedule report render with the GPU supervisor first")
        change_path = base / 'renderings' / sid / 'change-regions' / 'renderings.json'
        changes = read_json(change_path) if change_path.is_file() else {}
        if (changes.get('complete') is not True or changes.get('actual_gaussian_rasterization') is not True) and not allow_missing_renders:
            raise RuntimeError(f'Native 3D change-region renders missing for {sid}')
        change_renderings[sid] = changes.get('records', [])
        for arm in ARMS:
            path = output / "ply" / sid / f"{arm}.ply"
            export_ply(path, xyz[sid], point_colors(grid[arm][sid], identities[arm][sid]), grid[arm][sid], identities[arm][sid])
            ply_files.append(dict(scene_id=sid, arm=arm, ply=str(path), vertices=len(xyz[sid])))
        for record in renderings[sid]:
            if record['camera']['uid'] not in specs[sid]['report_camera_uids']:
                continue
            name = record["camera"]["image_name"]
            # Two modest panels preserve readable instances rather than making
            # one extremely wide seven-arm thumbnail.
            for index, arms in enumerate((("B0", "legacy_B_initial", "A", "B"), ("B", "C", "D", "E"))):
                path = output / "scenes" / sid / f"{name}-{index}.jpg"
                panel([record["images"][arm] for arm in arms], list(arms), path,
                      f"{sid} / {name} / diagnostic held-out H / original Gaussian geometry / stable UID colors", width=380)
                scene_panels.append(dict(scene_id=sid, camera_uid=record["camera"]["uid"], path=str(path)))
    declines = load_csv(base / "evaluation" / "all_degradations.csv")
    members = {sid: evaluation_gt_members(evaluation, sid) for sid in SCENES}
    degradation_rows = []
    for index, row in enumerate(declines):
        sid, before, after = row["scene_id"], row["baseline"], row["updated"]
        key = (row["domain"], int(row["instance_id"]))
        gt_members = members[sid][key]
        available = renderings[sid]
        artifact = dict(**row, rendering_status="missing", image="")
        if available:
            choice = next((item for item in view_choices[sid]['gt'] if item['domain'] == row['domain']
                           and item['instance_id'] == int(row['instance_id'])), None)
            if choice is not None and choice.get('camera_uid') is None:
                artifact.update(rendering_status=choice['status'], gt_mapped_gaussians=len(gt_members))
                degradation_rows.append(artifact)
                continue
            if choice is not None:
                camera = next(item['camera'] for item in available if item['camera']['uid'] == choice['camera_uid'])
                projected_score = choice['projected_score']
            else:
                camera, projected_score = best_camera([r['camera'] for r in available], xyz[sid][gt_members])
            if projected_score <= 0:
                artifact.update(rendering_status='no_projection_in_available_render_cameras', gt_mapped_gaussians=len(gt_members))
                degradation_rows.append(artifact)
                continue
            record = next(r for r in available if r["camera"]["uid"] == camera["uid"])
            points = [xyz[sid][gt_members]]
            for arm, field in ((before, "baseline_prediction_id"), (after, "updated_prediction_id")):
                pid = int(row[field])
                if pid:
                    points.append(sampled(xyz[sid][grid[arm][sid].instance_ids.numpy() == pid], 4096))
            union = np.concatenate(points) if points else np.empty((0, 3))
            box = crop_box(camera, union)
            path = output / "degradations" / row["domain"] / row["comparison"] / f"{sid}-gt{row['instance_id']}.jpg"
            title = (f"{sid} / {row['domain']} GT {row['instance_id']} / {before} {float(row['baseline_iou']):.4f}"
                     f" -> {after} {float(row['updated_iou']):.4f} / delta {float(row['delta_iou']):+.4f}")
            panel([record["rgb"], record["images"][before], record["images"][after]],
                  ["Original RGB", f"{before}: rendered 3D instances", f"{after}: rendered 3D instances"],
                  path, title, box=box)
            artifact.update(rendering_status="projected_support" if projected_score > 0 else "GT_not_visible_or_unrepresented_in_this_view",
                            image=str(path), camera_uid=camera["uid"], camera_role=camera.get('report_role'),
                            camera_selection='evaluation_only_after_prediction_and_metric_freeze', gt_mapped_gaussians=len(gt_members))
        degradation_rows.append(artifact)
    write_csv(output / "all_degradations_with_images.csv", degradation_rows)
    false_positive_rows = []
    for row in load_csv(base / "evaluation" / "false_positive_changes.csv"):
        if row["state"] != "new":
            continue
        sid, after = row["scene_id"], row["arm"]
        pair = evaluation["domains"][row["domain"]]["comparisons"][row["comparison"]]
        before = pair["baseline"]
        pid = int(row["prediction_id"])
        points = xyz[sid][grid[after][sid].instance_ids.numpy() == pid]
        artifact = dict(**row, rendering_status="missing", image="")
        if renderings[sid]:
            choice = next((item for item in view_choices[sid]['predictions'] if item['uid'] == row['uid']), None)
            if choice is not None and choice.get('camera_uid') is None:
                artifact.update(rendering_status=choice['status'])
                false_positive_rows.append(artifact)
                continue
            if choice is not None:
                camera = next(item['camera'] for item in renderings[sid] if item['camera']['uid'] == choice['camera_uid'])
                projected_score = choice['projected_score']
            else:
                camera, projected_score = best_camera([r['camera'] for r in renderings[sid]], points)
            if projected_score <= 0:
                artifact.update(rendering_status='no_projection_in_available_render_cameras')
                false_positive_rows.append(artifact)
                continue
            record = next(r for r in renderings[sid] if r["camera"]["uid"] == camera["uid"])
            path = output / "new_false_positives" / row["domain"] / row["comparison"] / f"{sid}-prediction{pid}.jpg"
            panel([record["rgb"], record["images"][before], record["images"][after]],
                  ["Original RGB", f"{before}: rendered 3D instances", f"{after}: rendered 3D instances"],
                  path, f"{sid} / {row['domain']} / {row['comparison']} / new FP@0.50 / UID {row['uid']}",
                  box=crop_box(camera, points))
            artifact.update(rendering_status="projected_support" if projected_score > 0 else "not_visible_in_report_camera",
                            image=str(path), camera_uid=camera["uid"], camera_role=camera.get('report_role'),
                            camera_selection='evaluation_only_after_prediction_and_metric_freeze')
        false_positive_rows.append(artifact)
    write_csv(output / "all_new_false_positives_with_images.csv", false_positive_rows)
    prediction_degradation_rows = prediction_degradation_panels(base, output, xyz, grid, identities, renderings, view_choices)
    diagnostics = collect_failure_diagnostics(base, output, evaluation, identities)
    mechanisms = write_diagnostic_pages(base, output, evaluation, identities, diagnostics)
    summary = dict(complete=all(renderings.values()), scene_count=2, arms=list(ARMS),
        evaluation=str(base / "evaluation" / "evaluation.json"),
        actual_gaussian_renderings=bool(all(renderings.values())), ply_files=ply_files, scene_panels=scene_panels,
        degradation_count=len(degradation_rows), degradation_images=sum(bool(r["image"]) for r in degradation_rows),
        degradation_table=str(output / "all_degradations_with_images.csv"),
        new_false_positive_count=len(false_positive_rows), new_false_positive_images=sum(bool(r["image"]) for r in false_positive_rows),
        prediction_degradation_count=len(prediction_degradation_rows),
        prediction_degradation_images=sum(bool(row['image']) for row in prediction_degradation_rows),
        failure_diagnostics=diagnostics['summary'], mechanism_index=str(output / 'diagnostics' / 'mechanism_index.csv'),
        change_region_jobs=sum(len(rows) for rows in change_renderings.values()),
        change_region_images=sum(len(row['images']) for rows in change_renderings.values() for row in rows),
        caveats=["These two scenes and old diagnostic objects have already been examined; no independent generalization claim.",
                 "Colored PLY contains all original Gaussian centers, not new geometry; screenshots use native Gaussian rasterization.",
                 "Four diagnostic H overview cameras are frozen before inference; additional degradation cameras use geometric projection only after predictions and metrics are frozen.",
                 "2D mechanism panels use the first frozen construction view and do not replace native 3D renderings.",
                 "Geometric class matches are diagnostic, not identity truth; semantic relation correctness remains unknown/pending visual review.",
                 "A projected GT support region may be occluded; unavailable or unrepresented cases remain listed."])
    write_json(output / "report.json", summary)
    rows = []
    for domain, data in evaluation["domains"].items():
        for arm, condition in data["conditions"].items():
            s = condition["summary"]
            rows.append(dict(domain=domain, arm=arm, GT=s["gt_instances"], IoU=f"{s['mean_iou']:.4f}",
                recall50=f"{s['recall_50']:.4f}", FP50=s["false_positive_50"], split=s["split_gt"], merge=s["merged_predictions"]))
    local_ap = [row for row in load_csv(base / 'evaluation' / 'metrics.csv')
                if row.get('scene_id') in ('scene_macro', 'pooled') and 'local_geometry_ap50' in row]
    parts = ["<!doctype html><html lang='zh'><meta charset='utf-8'><title>类别关系配对结果</title>",
        "<style>body{max-width:1500px;margin:32px auto;padding:0 24px;font:16px/1.55 system-ui;background:#f5f5f2;color:#192521}"
        "table{border-collapse:collapse;background:white;margin:20px 0}td,th{padding:7px 12px;border:1px solid #ccd4ce}"
        "img{max-width:100%;height:auto}figure{margin:24px 0;padding:12px;background:white}a{color:#006853}</style>",
        "<h1>既有两个场景：完整配对结果</h1><p>374 个 C0；38 个旧 GT 与 103 个完整 GT 分开统计。"
        "这是已反复查看场景上的配对比较，不是独立泛化验证。三维图由原 Gaussian 原生渲染；同一 UID 在各组颜色固定。</p>",
        _html_table(rows, ["domain", "arm", "GT", "IoU", "recall50", "FP50", "split", "merge"]),
        f"<p>ScanNet200 本地协议适配 AP：{html.escape(evaluation['official_ap']['status'])}，非官方服务器成绩。</p>",
        _html_table(load_csv(base / "evaluation" / "official_ap.csv"), ["arm", "status", "AP", "AP50", "AP25"]),
        '<p>下面是本地冻结协议的AP诊断（38与103分别统计），与上面的ScanNet200协议适配AP分开。local_geometry_ap50为类别无关，local_semantic指标含类别；scene_macro与pooled不同，不能互换。</p>',
        _html_table(local_ap, ['domain', 'arm', 'scene_id', 'local_geometry_ap50', 'local_semantic_map_50_95', 'local_semantic_ap50']),
        '<p><a href="diagnostics/index.html">全部失败、分类诊断、关系冲突、写回争用与机制作用链</a>。无观察来源：' +
        str(diagnostics['summary']['sources_without_views']) + '；单视角来源：' + str(diagnostics['summary']['single_view_sources']) +
        '；全部来源：' + str(diagnostics['summary']['source_count']) + '；冻结物体：' + str(diagnostics['summary']['object_count']) + '。</p>',
        "<h2>完整指标与所有对象</h2><ul>"]
    for name, path in evaluation["files"].items():
        parts.append(f"<li><a href='{html.escape(_relative(path, output))}'>{html.escape(name)}</a></li>")
    parts.extend(["<li><a href='all_degradations_with_images.csv'>全部GT退化及对应图</a></li>"
                  "<li><a href='all_new_false_positives_with_images.csv'>全部新增假阳性及对应图</a></li>"
                  "<li><a href='all_prediction_degradations_with_images.csv'>全部逐预测退化及对应图</a></li></ul>", "<h2>三维 PLY</h2><ul>"])
    for row in ply_files:
        parts.append(f"<li><a href='{html.escape(_relative(row['ply'], output))}'>{row['scene_id']} / {row['arm']}</a>"
                     f" — 全部 {row['vertices']} 个原 Gaussian 中心</li>")
    parts.append("</ul><h2>冻结H视角的整场三维结果</h2><p>四张诊断留出H视角用于主全景。下方退化对象图另在预测和指标冻结后，从全部已注册原相机按几何投影选相机；每张比较图的各条件共用相机。这种evaluation-only选择不参与推理、选择或评分。二维机制页固定使用objects.views第一张构造照片。</p>")
    for row in scene_panels:
        parts.append(f"<figure><figcaption>{html.escape(row['camera_uid'])}</figcaption><img loading='lazy' src='{html.escape(_relative(row['path'], output))}'></figure>")
    parts.append('<h2>实际三维新增、删除及误收区域</h2><p>下面仍使用原Gaussian原生渲染和四张固定H相机。新增图绿色标示归属发生变化后进入某UID的成员；删除图红色标示从原UID退出的成员。一次身份转移会同时出现在两图。误收图按现有一对一匹配，在有效评价顶点上判定后映射到Gaussian：红色强度表示该Gaussian所对应有效顶点中的误收比例。灰色也包括未知、未映射与忽略区域，不能解读为分割正确；混合对应保留比例与冲突记录。这是评价映射诊断，不是Gaussian真值。</p>')
    for sid, records in change_renderings.items():
        index_path = base / 'renderings' / sid / 'change-regions' / 'renderings.json'
        parts.append('<p>' + html.escape(sid) + ' — <a href="' + html.escape(_relative(index_path, output)) + '">全部定义、计数及映射数组路径</a></p>')
        for record in records:
            for entry in record['images']:
                label = sid + ' / ' + record['title'] + ' / ' + entry['camera_uid']
                parts.append('<figure><figcaption>' + html.escape(label) + '</figcaption><img loading="lazy" src="' + html.escape(_relative(entry['image'], output)) + '"></figure>')
    parts.append(f"<h2>全部退化（{len(degradation_rows)} 条配对记录）</h2><p>不筛选成功案例。相同GT可能在不同评价口径或比较中重复出现；这些不是独立样本。</p>")
    for row in degradation_rows:
        label = f"{row['domain']} / {row['scene_id']} / GT {row['instance_id']} / {row['comparison']} / {float(row['delta_iou']):+.4f}"
        parts.append(f"<figure><figcaption>{html.escape(label)} — {html.escape(row['rendering_status'])} / {html.escape(str(row.get('camera_uid', '')))} / {html.escape(str(row.get('camera_role', '')))}</figcaption>")
        if row["image"]:
            parts.append(f"<img loading='lazy' src='{html.escape(_relative(row['image'], output))}'>")
        parts.append("</figure>")
    parts.append(f"<h2>全部新增假阳性（{len(false_positive_rows)} 条配对记录）</h2>")
    for row in false_positive_rows:
        label = f"{row['domain']} / {row['scene_id']} / {row['comparison']} / {row['uid']}"
        parts.append(f"<figure><figcaption>{html.escape(label)} — {html.escape(row['rendering_status'])}</figcaption>")
        if row["image"]:
            parts.append(f"<img loading='lazy' src='{html.escape(_relative(row['image'], output))}'>")
        parts.append("</figure>")
    parts.append(f'<h2>全部逐预测退化（{len(prediction_degradation_rows)} 条配对记录）</h2><p>缺失侧保留missing，不补零IoU、不推断身份；无任何相机投影的对象保留记录，不用空白图冒充展示。</p>')
    for row in prediction_degradation_rows:
        label = f"{row['domain']} / {row['comparison']} / {row['uid']} / {row.get('degradation_reasons', '')}"
        parts.append('<figure><figcaption>' + html.escape(label) + ' — ' + html.escape(row['rendering_status']) + '</figcaption>')
        if row['image']:
            parts.append("<img loading='lazy' src='" + html.escape(_relative(row['image'], output)) + "'>")
        parts.append('</figure>')
    parts.append('<h2>退化相关UID的固定构造视角机制对照</h2><p>每页列出A–E的区域编号、实际正负点、最终二维边界、多视图G2成员与写回数量。语义关系判断是否正确仍为pending_visual_review/unknown。</p>')
    parts.append(_html_table(mechanisms, ['uid', 'status', 'selected_camera_uid', 'page_path'], output=output))
    parts.append("</html>")
    (output / "index.html").write_text("\n".join(parts), encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    render = commands.add_parser("render", help="GPU stage; launch only through the existing supervisor")
    render.add_argument("--manifest", type=Path, required=True)
    build = commands.add_parser("build", help="CPU static report and colored Gaussian-center PLY")
    build.add_argument("--manifest", type=Path, required=True)
    build.add_argument("--allow-missing-renders", action="store_true", help="Explicit incomplete draft; never claims rendered 3D results")
    args = parser.parse_args()
    if args.command == "render":
        from .memory import profile_memory
        with profile_memory('report-render'):
            render_all(args.manifest)
    else:
        print(json.dumps(build_report(args.manifest, allow_missing_renders=args.allow_missing_renders),
                         ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

"""CPU-only original DEV2: all 38 GT, ten held-out masks and five fixed tails.

The free instance slots are associated with frozen C0/B0 source geometry before
opening any annotation. This diagnostic association is not model inference,
does not alter predictions, and is distinct from scene one-to-one GT matching.
"""
from __future__ import annotations

import argparse
import csv
import html
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.optimize import linear_sum_assignment
import torch

from category_priors.joint_instance.comparison import compare_frozen, _digest_arrays
from category_priors.joint_instance.data import physical_id, taxonomy
from category_priors.joint_instance.evaluation import load_frozen_predictions
from experiments.joint_instance.import_baseline import CLASS_NAMES, LEGACY_ROOT, SCENES, inputs, read, resolve


TAIL = (("scene0025_01", "15:32", "fan", 28), ("scene0025_01", "17:28", "cup", 23),
        ("scene0025_01", "17:29", "cup", 109), ("scene0025_01", "18:27", "phone", 122),
        ("scene0645_00", "18:13", "phone", 41))
REPAIR = Path("artifacts/dev2-object-scope-v2-20260909/multiview-repair-20260918")


def save(path: Path, value):
    if path.exists():
        if read(path) != value:
            raise ValueError(f"Existing derived content differs; refusing to overwrite: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(value, indent=2, allow_nan=False) + "\n")


def write_csv(path: Path, rows: list[dict]):
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, list(dict.fromkeys(key for row in rows for key in row)))
        writer.writeheader(); writer.writerows(rows)


def _sources(root, specs, frozen_b0, import_record):
    sources, count = {}, 0
    for sid, spec in specs.items():
        reservoir = resolve(root, spec["reservoir"])
        metadata = read(reservoir / "reservoir.json")
        count += len(metadata["candidates"])
        with np.load(reservoir / "reservoir.npz", allow_pickle=False) as archive:
            for index, row in enumerate(metadata["candidates"]):
                uid = f"{sid}:C0:{int(row['candidate_id']):06d}"
                start, stop = archive["support_indptr"][index:index + 2]
                sources[uid] = archive["support_ids"][start:stop].copy()
            # Bind the imported masks to the historical reservoir as well.
            labels = archive["b0_labels"]
            for row in import_record["scenes"][sid]["slots"]:
                members = np.flatnonzero(labels == row["original_id"])
                actual = np.flatnonzero(frozen_b0[sid].instance_ids.numpy() == row["slot_id"])
                if not np.array_equal(members, actual):
                    raise ValueError(f"Original B0 import disagrees with frozen reservoir: {sid}")
                sources[f"{sid}:B0:{row['original_id']:06d}"] = members
    if count != 374:
        raise ValueError(f"Fixed C0 denominator changed: {count} != 374")
    return sources


def _cohort(root, plan):
    cases = []
    for case in plan["local_cases"]:
        view = case["views"][2]
        cases.append(dict(case_id=case["case_id"], kind="local", scene_id=case["scene_id"],
                          uid=case["candidate_uid"], camera_uid=view["camera_uid"], rgb=view["rgb"],
                          metric="heldout_2d_original_foreground_and_uncertainty", annotation_view=2))
    for sid, gt_id, cls, source_id in TAIL:
        uid = f"{sid}:C0:{source_id:06d}"
        panel = read(root / REPAIR / "core-v7/category/diagnostic-scenes" / sid / "panels.json")[uid]
        cases.append(dict(case_id="tail-" + uid.replace(":", "_"), kind="tail", scene_id=sid, uid=uid,
                          camera_uid=panel["heldout"], gt_id=gt_id, target_class=cls,
                          metric="fixed_source_3d_original_gt"))
    if len(cases) != 15 or sum(row["kind"] == "local" for row in cases) != 10:
        raise ValueError("The original ten-local/five-tail cohort is incomplete")
    return cases


def associate(prediction, members, minimum_iou):
    labels = prediction.instance_ids.numpy()
    members = np.unique(np.asarray(members, dtype=np.int64))
    if len(members) and (members[0] < 0 or members[-1] >= len(labels)):
        raise ValueError("Frozen source Gaussian indices exceed the prediction domain")
    masses = np.bincount(labels, minlength=len(prediction.class_ids) + 1)[1:]
    overlap = np.bincount(labels[members], minlength=len(masses) + 1)[1:]
    union = masses + len(members) - overlap
    iou = np.divide(overlap, union, out=np.zeros(len(masses)), where=union > 0)
    best = int(iou.argmax()) if len(iou) else -1
    accepted = best >= 0 and overlap[best] > 0 and iou[best] >= minimum_iou
    return dict(slot_id=best + 1 if accepted else None, best_gaussian_iou=float(iou[best]) if best >= 0 else 0.,
                source_coverage=float(overlap[best] / len(members)) if best >= 0 and len(members) else 0.,
                source_gaussians=len(members), associated_gaussians=int(masses[best]) if accepted else 0,
                status="associated" if accepted else "no_slot_above_fixed_overlap_threshold")


def _geometry(root, plan, specs, predictions, output):
    # These evaluation-only imports and GT reads occur after all associations.
    from category_priors.evaluator import load_ground_truth_npz, load_ply_xyz, apply_transform, map_gaussians_to_gt
    from category_priors.recheck_evaluation import ground_truth_objects
    from category_priors.taxonomy import load_taxonomy
    reference = resolve(root, plan["reference_output"])
    manifest = read(reference / "evaluation-manifest.json")
    vocab = taxonomy()
    result, entries, object_records = {}, [], {}
    for spec in manifest["scenes"]:
        sid = spec["scene_id"]
        gx, gt = load_ground_truth_npz(resolve(root, spec["gt_npz"]), sid)
        gaussian_xyz = apply_transform(load_ply_xyz(resolve(root, spec["gaussian_ply"])), spec["gaussian_to_gt_transform"])
        if any(predictions[name][sid].instance_ids.numel() != len(gaussian_xyz) for name in predictions):
            raise ValueError(f"Conditions do not share the original full Gaussian domain: {sid}")
        mapping, diagnostics = map_gaussians_to_gt(gx, gaussian_xyz, np.arange(len(gaussian_xyz)), .05)
        objects = ground_truth_objects(gt, gx, load_taxonomy().canonical_classes, 100)
        ids = np.zeros(len(gx), dtype=np.int64)
        classes, rows = [], []
        for index, obj in enumerate(objects, 1):
            ids[obj.mask] = index
            classes.append(vocab["class_names"].index(CLASS_NAMES[obj.class_name]))
            rows.append(dict(instance_id=index, original_gt_id=obj.gt_id, original_class=obj.class_name,
                             vertices=int(obj.mask.sum())))
        target = output / "evaluation-inputs" / f"{sid}-original-38-target.npz"
        target.parent.mkdir(parents=True, exist_ok=True)
        target_arrays = dict(instance_ids=ids, instance_classes=np.array(classes, dtype=np.int64))
        if target.exists():
            with np.load(target, allow_pickle=False) as existing:
                if set(existing.files) != set(target_arrays) or any(
                        existing[key].dtype != value.dtype or not np.array_equal(existing[key], value)
                        for key, value in target_arrays.items()):
                    raise ValueError(f"Existing derived target differs; refusing to overwrite: {target}")
        else:
            with target.open("xb") as stream:
                np.savez_compressed(stream, **target_arrays)
        map_path = target.with_name(sid + "-mesh-mapping.npy")
        if map_path.exists():
            existing = np.load(map_path, allow_pickle=False)
            if existing.dtype != mapping.dtype or not np.array_equal(existing, mapping):
                raise ValueError(f"Existing derived correspondence differs; refusing to overwrite: {map_path}")
        else:
            with map_path.open("xb") as stream:
                np.save(stream, mapping)
        entries.append(dict(scene_id=sid, physical_scene_id=physical_id(sid), mesh_mapping=str(map_path), mesh_target=str(target)))
        result[sid] = dict(mapping=mapping, objects=objects, diagnostics=diagnostics)
        object_records[sid] = rows
    if set(result) != set(SCENES) or sum(len(value["objects"]) for value in result.values()) != 38:
        raise ValueError("The original two-scene 38-GT denominator changed")
    manifest_path = output / "original-dev2-evaluation-manifest.json"
    save(manifest_path, dict(protocol="original_dev2_38_gt_diagnostics_not_scannet200_benchmark",
                             label_ids=vocab["label_ids"], evaluation=entries))
    save(output / "original-gt-identities.json", object_records)
    return result, manifest_path, object_records


def _contributor_data(root, plan, specs, case):
    sid, uid = case["scene_id"], case["camera_uid"]
    reference = plan["contributor_files"].get(uid)
    if reference:
        path = resolve(root, reference["path"])
        if reference["kind"] == "npy_record":
            base = path.parents[2]
            arrays = reference["arrays"]
            ids, maximum, opacity = (np.load(base / arrays[key]["path"], allow_pickle=False) for key in ("ids", "max", "opacity"))
        else:
            with np.load(path, allow_pickle=False) as archive:
                ids = archive["contributor_ids"] if "contributor_ids" in archive else archive["ids"]
                key = next(key for key in ("maximum", "max_contribution", "weights") if key in archive)
                maximum, opacity = archive[key], archive["opacity"]
    else:
        # Direct original cache path avoids broken historical absolute symlinks.
        path = root / REPAIR / "category/contributors" / sid / (uid.replace(":", "_") + ".npz")
        with np.load(path, allow_pickle=False) as archive:
            ids, maximum, opacity = archive["ids"], archive["maximum"], archive["opacity"]
    rgb_path = resolve(root, case["rgb"]) if "rgb" in case else resolve(root, specs[sid]["images_path"]) / (uid.split(":", 1)[1] + ".jpg")
    rgb = np.asarray(Image.open(rgb_path).convert("RGB"))
    if ids.shape != rgb.shape[:2] or maximum.shape != ids.shape or opacity.shape != ids.shape:
        raise ValueError(f"Cached contributors and RGB differ: {uid}")
    return rgb, ids, (ids >= 0) & (maximum > 0) & (opacity > 0)


def _panel(rgb, entries, path, title):
    width = 450
    height = round(rgb.shape[0] * width / rgb.shape[1])
    columns = min(3, len(entries))
    canvas = Image.new("RGB", (width * columns, 60 + (height + 45) * ((len(entries) + columns - 1) // columns)), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 8), title, fill="black")
    for index, (label, mask) in enumerate(entries):
        im = rgb.copy()
        if mask is not None:
            im[mask] = (im[mask] * .45 + np.array([0, 220, 255]) * .55).astype(np.uint8)
        x, y = (index % columns) * width, 60 + (index // columns) * (height + 45)
        canvas.paste(Image.fromarray(im).resize((width, height)), (x, y + 38))
        draw.text((x + 5, y + 5), label, fill="black")
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path, quality=90)


def _class_aware_rows(prediction, geometry, identities):
    mapping, objects = geometry["mapping"], geometry["objects"]
    labels = np.zeros(len(mapping), dtype=np.int64)
    valid = mapping >= 0
    labels[valid] = prediction.instance_ids.numpy()[mapping[valid]]
    matrix = np.zeros((len(prediction.class_ids), len(objects)))
    names = taxonomy()["class_names"]
    for slot in range(1, len(prediction.class_ids) + 1):
        mask = labels == slot
        predicted_class = int(prediction.class_ids[slot - 1])
        if not mask.any() or predicted_class < 0:
            continue
        for column, obj in enumerate(objects):
            if names[predicted_class] == CLASS_NAMES[obj.class_name]:
                intersection = int((mask & obj.mask).sum())
                matrix[slot - 1, column] = intersection / max(1, int(mask.sum() + obj.mask.sum()) - intersection)
    row, col = linear_sum_assignment(-matrix)
    assigned = {int(c): float(matrix[r, c]) for r, c in zip(row, col)}
    return [dict(record, class_aware_iou=assigned.get(index, 0.)) for index, record in enumerate(identities)]


def run(root: Path, baseline: Path, condition_dirs: dict[str, Path], output: Path,
        minimum_iou: float = .01, *, resume: bool = False):
    root, baseline, output = root.resolve(), baseline.resolve(), output.resolve()
    existing_output = output.exists()
    if existing_output:
        if not resume:
            raise FileExistsError(f"Choose a new diagnostic output directory, or explicitly resume its unfinished association stage: {output}")
        if not output.is_dir():
            raise FileExistsError("Diagnostic output must be a directory")
        if not (output / "source-associations-before-gt.json").is_file():
            raise ValueError("Resume requires the existing frozen source associations")
    if not 0 <= minimum_iou <= 1 or "B0" in condition_dirs:
        raise ValueError("association-min-iou must be in [0,1]; B0 is reserved for the original import")
    plan, specs = inputs(root)
    directories = dict(B0=baseline, **{name: path.resolve() for name, path in condition_dirs.items()})
    # All predictions and source geometry are frozen before any annotation read.
    predictions = {name: {sid: load_frozen_predictions(path / f"{sid}.npz") for sid in SCENES}
                   for name, path in directories.items()}
    for name, scenes in predictions.items():
        for sid, prediction in scenes.items():
            if prediction.scene_id != sid or prediction.physical_scene_id != physical_id(sid):
                raise ValueError(f"Prediction identity mismatch: {name}/{sid}")
            if (prediction.class_ids >= 200).any():
                raise ValueError(f"Prediction class exceeds ScanNet200: {name}/{sid}")
    import_record = read(baseline / "import.json")
    sources = _sources(root, specs, predictions["B0"], import_record)
    cases = _cohort(root, plan)
    associations = {case["case_id"]: {name: associate(scenes[case["scene_id"]], sources[case["uid"]], minimum_iou)
                                        for name, scenes in predictions.items()} for case in cases}
    output.mkdir(parents=True, exist_ok=existing_output)
    # save() accepts an existing association file only if its complete content
    # equals the newly frozen association. No evaluation label is open yet.
    save(output / "source-associations-before-gt.json", dict(
        rule="independent_per_fixed_source_maximum_Gaussian_IoU; lowest_slot_id_breaks_ties; no_GT_or_image_mask_reads",
        minimum_iou=minimum_iou, C0_denominator=374, cohort=cases, associations=associations,
        limitation="Association is a diagnostic identity proxy. It is not retained source lineage and can miss a correctly segmented whole object with very little source overlap."))
    comparison_path = output / "scene-comparison.json"
    comparison = read(comparison_path) if comparison_path.exists() else None
    if comparison is not None:
        expected = {name: {sid: dict(path=str(directory / f"{sid}.npz"),
            prediction_points=predictions[name][sid].instance_ids.numel(),
            frozen_payload_sha256=_digest_arrays(predictions[name][sid].instance_ids.numpy(),
                predictions[name][sid].class_ids.numpy(), predictions[name][sid].scores.numpy()))
            for sid in SCENES} for name, directory in directories.items()}
        if comparison.get("predictions") != expected:
            raise ValueError("Cannot resume diagnostics with different prediction files or payloads")
        summary_path = output / "summary.json"
        if summary_path.exists() and (output / "index.html").is_file():
            report = read(summary_path)
            if (report.get("gt_count"), report.get("local_count"), report.get("tail_count")) != (38, 10, 5):
                raise ValueError("Completed diagnostic denominator changed")
            if set(report["summary"]) != set(directories) or len(report["figures"]) != 15:
                raise ValueError("Completed diagnostics do not contain all three conditions and 15 cases")
            for figure in report["figures"]:
                with Image.open(output / figure["path"]) as image:
                    image.verify()
            required_csv = ["all-38-gt.csv", "diagnostic-15.csv"] + (["diagnostic-pairs.csv"] if len(directories) > 1 else [])
            for name in required_csv:
                if not (output / name).is_file():
                    raise ValueError(f"Completed diagnostics missing {name}")
            return report
    geometry, manifest, identities = _geometry(root, plan, specs, predictions, output)
    if comparison is None:
        comparison = compare_frozen(manifest, directories, "B0", comparison_path)
    annotations = {row["case_id"]: row for row in read(resolve(root, plan["reference_output"]) / "offline-evaluation-inputs.json")}
    rows, figures, all_gt = [], [], []
    for name, scenes in predictions.items():
        for sid, prediction in scenes.items():
            aware = _class_aware_rows(prediction, geometry[sid], identities[sid])
            agnostic = {row["instance_id"]: row for row in comparison["conditions"][name]["scenes"][sid]["instances"]}
            for record in aware:
                record.update(condition=name, scene_id=sid, class_agnostic_iou=agnostic[record["instance_id"]]["iou"])
                all_gt.append(record)
    for case in cases:
        sid = case["scene_id"]
        rgb, contributor, positive = _contributor_data(root, plan, specs, case)
        entries = [("RGB - heldout view", None)]
        if case["kind"] == "local":
            annotation = annotations[case["case_id"]]["views"][case["annotation_view"]]
            fg = np.asarray(Image.open(resolve(root, annotation["foreground"]))) > 0
            uncertain = np.asarray(Image.open(resolve(root, annotation["uncertain"]))) > 0
            if fg.shape != positive.shape or uncertain.shape != positive.shape:
                raise ValueError("Original human annotation does not match its heldout view")
            entries.append(("Original foreground (uncertainty excluded)", fg & ~uncertain))
        for name, scenes in predictions.items():
            prediction = scenes[sid]
            association = associations[case["case_id"]][name]
            slot = association["slot_id"]
            members = np.flatnonzero(prediction.instance_ids.numpy() == slot) if slot is not None else np.empty(0, np.int64)
            projected = positive & np.isin(contributor, members)
            if case["kind"] == "local":
                valid = ~uncertain
                intersection = int((projected & fg & valid).sum())
                union = int(((projected | fg) & valid).sum())
                iou = intersection / max(1, union)
            else:
                mapped = geometry[sid]["mapping"]
                mask = np.isin(mapped, members) & (mapped >= 0)
                obj = next(obj for obj in geometry[sid]["objects"] if obj.gt_id == case["gt_id"])
                intersection = int((mask & obj.mask).sum())
                union = int((mask | obj.mask).sum())
                iou = intersection / max(1, union)
            rows.append(dict(case_id=case["case_id"], scene_id=sid, uid=case["uid"], kind=case["kind"],
                             metric=case["metric"], condition=name, iou=iou, intersection=intersection, union=union,
                             camera_uid=case["camera_uid"], **association))
            entries.append((f"{name}: {'2D' if case['kind'] == 'local' else '3D'} IoU {iou:.3f}; slot {slot}", projected))
        path = output / "figures" / (case["case_id"] + ".jpg")
        _panel(rgb, entries, path, case["case_id"] + " | " + case["metric"])
        figures.append(dict(case_id=case["case_id"], path=str(path.relative_to(output))))
        print("EVALUATED", case["case_id"], flush=True)
    summary = {}
    for name in directories:
        selected = [row for row in rows if row["condition"] == name]
        values = [row for row in all_gt if row["condition"] == name]
        summary[name] = dict(gt_count=len(values), mean_3d_iou_class_agnostic=float(np.mean([row["class_agnostic_iou"] for row in values])),
                             mean_3d_iou_class_aware=float(np.mean([row["class_aware_iou"] for row in values])),
                             local_10_mean_heldout_2d_iou=float(np.mean([row["iou"] for row in selected if row["kind"] == "local"])),
                             tail_5_mean_fixed_source_3d_iou=float(np.mean([row["iou"] for row in selected if row["kind"] == "tail"])),
                             diagnostic_unassociated=sum(row["slot_id"] is None for row in selected))
    paired = []
    indexed = {(row["case_id"], row["condition"]): row for row in rows}
    for before, after in [("B0", name) for name in directories if name != "B0"] + ([("generic", "category")] if {"generic", "category"} <= directories.keys() else []):
        for case in cases:
            old, new = indexed[(case["case_id"], before)], indexed[(case["case_id"], after)]
            paired.append(dict(case_id=case["case_id"], kind=case["kind"], comparison=f"{after}_vs_{before}",
                               baseline_iou=old["iou"], updated_iou=new["iou"], delta_iou=new["iou"] - old["iou"],
                               rescued_at50=old["iou"] < .5 <= new["iou"], lost_at50=new["iou"] < .5 <= old["iou"]))
    write_csv(output / "all-38-gt.csv", all_gt)
    write_csv(output / "diagnostic-15.csv", rows)
    if paired:
        write_csv(output / "diagnostic-pairs.csv", paired)
    report = dict(protocol="original_dev2_fixed_denominator_diagnostics_not_official_AP", scenes=list(SCENES), C0_count=374,
                  gt_count=38, local_count=10, tail_count=5, association_minimum_iou=minimum_iou,
                  predictions_and_source_associations_frozen_before_GT=True, summary=summary, figures=figures,
                  geometry_mapping={sid: value["diagnostics"] for sid, value in geometry.items()},
                  limitation="Free-slot source associations are a fixed, GT-free diagnostic proxy; scene one-to-one results are reported separately. Tail panels show a heldout image, but their score is original GT 3D IoU, not a human 2D score.")
    save(output / "summary.json", report)
    body = ["<!doctype html><meta charset='utf-8'><title>Original DEV2 paired diagnostics</title>",
            "<style>body{font-family:sans-serif;max-width:1450px;margin:auto}img{max-width:100%}pre{white-space:pre-wrap}</style>",
            "<h1>Original B0 and fixed DEV2 diagnostics</h1>", "<p>2 scenes, 374 C0, original 38 GT, 10 heldout local masks, 5 fixed-source tails. These are diagnostics, not official AP.</p>",
            "<p>" + html.escape(report["limitation"]) + "</p>", "<pre>" + html.escape(json.dumps(summary, indent=2)) + "</pre>"]
    body += [f"<h2>{html.escape(row['case_id'])}</h2><img src='{html.escape(row['path'])}'>" for row in figures]
    (output / "index.html").write_text("\n".join(body), encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(LEGACY_ROOT))
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--condition", action="append", default=[], metavar="NAME=PATH")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--association-min-iou", type=float, default=.01)
    parser.add_argument("--resume", action="store_true",
                        help="Continue only an unfinished, identical source-association stage")
    args = parser.parse_args()
    conditions = {}
    for value in args.condition:
        name, separator, path = value.partition("=")
        if not separator or not name or not path or name in conditions:
            parser.error("Each --condition must be a unique NAME=PATH")
        conditions[name] = Path(path)
    report = run(args.root, args.baseline, conditions, args.output, args.association_min_iou, resume=args.resume)
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()

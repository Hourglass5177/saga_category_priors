"""CPU-only frozen-candidate replay of the four historical foreground cases."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from category_priors.observation_evidence import (
    actual_observed_domain, coverage_counts, coverage_foreground,
)
from experiments.object_explanation_v2.phone_foreground import (
    camera, erode, hidden_points, read, write, xyz_from_ply,
)

CASES = {
    "original-C4-01": "灯",
    "original-C4-02": "画",
    "original-C4-03": "瓶子",
    "original-C4-04": "电话",
}


def select_case(case, bank, plan, source, output, resolve, xyz, historical_g2):
    """Freeze the one-term intervention without opening evaluation annotations."""
    output.mkdir(parents=True, exist_ok=False)
    spec = read(resolve(plan["bindings"][case["scene_id"]]["spec"]["path"]))
    assets = read(resolve(plan["bindings"][case["scene_id"]]["assets"]["path"]))["scene"]
    count = len(xyz)
    frame_counts, domains = {}, []
    for view in bank["views"]:
        with np.load(resolve(plan["contributor_files"][view]["path"]), allow_pickle=False) as data:
            ids = data["contributor_ids"].copy()
            maximum, opacity = data["max_contribution"].copy(), data["opacity"].copy()
        valid = (ids >= 0) & (maximum > 0) & (opacity > 0)
        reliable = valid & (opacity >= .5) & (maximum >= .5 * opacity)
        cam = camera(spec, view.split(":")[1], ids.shape, resolve)
        hidden = hidden_points(xyz, cam, ids, reliable, assets["scene_scale_m_per_unit"])
        unknown = np.flatnonzero(hidden)
        pixel_hidden = hidden[np.maximum(ids, 0)] & (ids >= 0)
        old_fg = np.zeros(ids.shape, bool)
        new_fg, sam_union = old_fg.copy(), old_fg.copy()
        recovered_crop_rows = 0
        for saved_path in bank["reference_pool"]:
            path = resolve(saved_path)
            row = read(path / "observation.json")
            while row.get("replay_of"):
                path = resolve(row["replay_of"])
                row = read(path / "observation.json")
            if row["camera_uid"] != view or row["status"] != "complete":
                continue
            with np.load(path / "prediction.npz", allow_pickle=False) as data:
                mask = data["sam"].astype(bool)
                # Reproduce the saved score first, including its legacy domain.
                old_domain = (data["actual_observed_pixels"] if "actual_observed_pixels" in data
                              else data["observed_pixels"]).astype(bool)
                actual = actual_observed_domain(data, row.get("actual_input"))
            recovered_crop_rows += int(not np.array_equal(old_domain, actual))
            interior = erode(old_domain) & (erode(mask) | erode(~mask)) & ~pixel_hidden
            old_fg |= mask & interior & reliable
            new_fg |= coverage_foreground(mask, actual, ids, maximum, opacity, unknown)
            sam_union |= mask & actual
        frame_counts[view] = (
            coverage_counts(old_fg, ids, count),
            coverage_counts(new_fg, ids, count),
        )
        domains.append(dict(
            view=view, sam_foreground=int(sam_union.sum()), old_scored=int(old_fg.sum()),
            new_scored=int(new_fg.sum()), hidden_ids=int(hidden.sum()),
            recovered_actual_crop_rows=recovered_crop_rows,
            old_scored_outside_new=int((old_fg & ~new_fg).sum()),
        ))
        print(json.dumps(dict(case=case["case_id"], foreground=domains[-1])), flush=True)

    def members(candidate):
        with np.load(resolve(candidate["members_file"]), allow_pickle=False) as data:
            value = data["members"].astype(np.int64)
        if np.any(value < 0) or np.any(value >= count):
            raise ValueError("Candidate membership outside the frozen Gaussian domain")
        return value

    rows = []
    for candidate in bank["candidates"]:
        value = members(candidate)
        before, after = [], []
        for old_counts, new_counts in frame_counts.values():
            # The production fix retains legacy view eligibility.
            if old_counts.sum() > 0:
                before.append(1 - float(old_counts[value].sum()) / old_counts.sum())
                if new_counts.sum() > 0:
                    after.append(1 - float(new_counts[value].sum()) / new_counts.sum())
        q = candidate["quality"]
        old_missing = float(np.mean(before)) if before else None
        if ((old_missing is None) != (q["missing_loss"] is None)
                or old_missing is not None and not np.isclose(
                    old_missing, q["missing_loss"], rtol=0, atol=1e-12)):
            raise ValueError("Cached foreground replay differs: " + candidate["id"])
        new_missing = float(np.mean(after)) if after else None
        energy = None if new_missing is None or q["energy"] is None else (
            new_missing + q["background_loss"] + q["size_penalty"]) / 3
        rows.append(dict(
            id=candidate["id"], member_count=len(value), old_missing=q["missing_loss"],
            new_missing=new_missing, background=q["background_loss"], size=q["size_penalty"],
            old_energy=q["energy"], new_energy=energy,
            separation_conflict=q["separation_conflict"], members_file=candidate["members_file"],
        ))
    allowed = [r for r in rows if r["new_energy"] is not None
               and not r["separation_conflict"] and r["member_count"] >= 3]
    winner = min(allowed, key=lambda r: (
        r["new_energy"], r["id"] != "baseline", r["member_count"], r["id"]))
    selected = members(winner)
    old_scene = read(source / "category/local-scenes" / case["scene_id"] / "scene.json")
    labels = np.asarray(old_scene["point_labels"], np.int64)
    own_label = next(int(k) for k, v in old_scene["instances"].items()
                     if v["object_uid"] == bank["uid"])
    other_owner = (labels >= 0) & (labels != own_label)
    predictions = dict(
        bank_baseline=members(next(r for r in bank["candidates"] if r["id"] == "baseline")),
        before_selected=members(next(r for r in bank["candidates"] if r["id"] == bank["selected_id"])),
        before=np.flatnonzero(labels == own_label),
        after_selected=selected,
        after=selected[~other_owner[selected]],
    )
    with np.load(historical_g2 / case["case_id"] / "proposal.npz", allow_pickle=False) as data:
        predictions["early_G2"] = data["G2"].astype(np.int64)
    if any(np.any(m < 0) or np.any(m >= count) for m in predictions.values()):
        raise ValueError("Prediction membership outside the frozen Gaussian domain")
    np.savez_compressed(output / "members.npz", **predictions)
    decision = dict(
        case=case["case_id"], label=CASES[case["case_id"]], candidate_count=len(rows),
        old_selected=bank["selected_id"], new_selected=winner["id"], winner=winner,
        foreground_domains=domains, old_scoring_reproduced=True,
        only_change="Missing-coverage foreground uses actual image domain without contributor dominance gate",
        retained="Opacity >= 0.5, two-pixel erosion, original occlusion IDs; cached background, size, separation, equal weights and tie-break",
        ownership="Other objects frozen at original category output; remove their existing exclusive claims",
        new_conflicting_claims_removed=int(len(selected) - len(predictions["after"])),
        early_G2_file=str(historical_g2 / case["case_id"] / "proposal.npz"),
        training=False, gpu=False, new_candidates=False, evaluation_read=False,
    )
    write(output / "selection.json", decision)
    with (output / "scores.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("SELECTION FROZEN " + json.dumps(dict(
        case=case["case_id"], old=bank["selected_id"], new=winner["id"])), flush=True)


def evaluate_case(case, bank, plan, output, resolve, historical_g2):
    """Read the original held-out view only after all four decisions are saved."""
    decision = read(output / "selection.json")
    with np.load(output / "members.npz", allow_pickle=False) as data:
        predictions = {k: data[k].copy() for k in data.files}
    annotations = read(resolve(plan["reference_output"]) / "offline-evaluation-inputs.json")
    annotation = next(a for a in annotations if a["case_id"] == case["case_id"])["views"][2]
    evaluation = case["views"][2]
    assert evaluation["camera_uid"] not in bank["views"]
    foreground = np.asarray(Image.open(resolve(annotation["foreground"]))) > 0
    uncertain = np.asarray(Image.open(resolve(annotation["uncertain"]))) > 0
    with np.load(resolve(evaluation["contributors"]), allow_pickle=False) as data:
        ids = data["contributor_ids"].copy()
        projection = (ids >= 0) & (data["max_contribution"] > 0) & (data["opacity"] > 0)
    rgb = np.asarray(Image.open(resolve(evaluation["rgb"])).convert("RGB"))
    valid = ~uncertain
    total = int((foreground & valid).sum())
    metrics, masks = {}, {}
    for name, members in predictions.items():
        mask = projection & np.isin(ids, members)
        masks[name] = mask
        tp = int((mask & foreground & valid).sum())
        fp = int((mask & ~foreground & valid).sum())
        fn = total - tp
        metrics[name] = dict(
            iou=tp / max(1, tp + fp + fn), recall=tp / max(1, tp + fn),
            false_discovery=fp / max(1, tp + fp), tp=tp, fp=fp, fn=fn, members=int(len(members)),
        )
    old_result = read(historical_g2 / case["case_id"] / "result.json")
    old_view = next(v for v in old_result["views"] if v["camera_uid"] == evaluation["camera_uid"])
    for current, original in (("tp", "TP"), ("fp", "FP"), ("fn", "FN")):
        if metrics["early_G2"][current] != old_view["pixels"]["G2"][original]:
            raise ValueError("Early G2 evaluation is not on its historical pixel domain")
    recovery = dict(
        recovered_foreground_pixels=int((masks["after"] & ~masks["before"] & foreground & valid).sum()),
        newly_lost_foreground_pixels=int((masks["before"] & ~masks["after"] & foreground & valid).sum()),
        added_background_pixels=int((masks["after"] & ~masks["before"] & ~foreground & valid).sum()),
        removed_background_pixels=int((masks["before"] & ~masks["after"] & ~foreground & valid).sum()),
    )
    result = dict(
        selection=decision, metrics=metrics, recovery=recovery,
        evaluation_view=evaluation["camera_uid"], gt_foreground_pixels=total,
        interpretation="Known historical cases; this isolates foreground scoring, not category benefit",
        early_G2_counts_reproduced=True,
    )
    write(output / "result.json", result)
    np.savez_compressed(output / "evaluation.npz", rgb=rgb, foreground=foreground,
                        uncertain=uncertain, **masks)
    render(output, CASES[case["case_id"]], rgb, foreground, uncertain, masks, metrics)
    print(json.dumps(dict(case=case["case_id"], metrics=metrics, recovery=recovery)), flush=True)
    return result


def render(output, label, rgb, foreground, uncertain, masks, metrics):
    font_paths = [Path("/home/hust/3dgs-research/runtime/fonts/msyh.ttc"),
                  Path("C:/Windows/Fonts/msyh.ttc")]
    font_path = next((p for p in font_paths if p.exists()), None)
    font = ImageFont.truetype(str(font_path), 21) if font_path else ImageFont.load_default()
    entries = [
        ("原照片", None, None), ("人工标注", foreground, None),
        ("修改前", masks["before"], "before"), ("前景覆盖修正", masks["after"], "after"),
        ("候选库 baseline", masks["bank_baseline"], "bank_baseline"),
        ("早期有效 G2", masks["early_G2"], "early_G2"),
    ]
    yy, xx = np.where(foreground)
    pad = max(45, int(max(np.ptp(xx), np.ptp(yy)) * .4))
    x0, x1 = max(0, xx.min() - pad), min(rgb.shape[1], xx.max() + pad + 1)
    y0, y1 = max(0, yy.min() - pad), min(rgb.shape[0], yy.max() + pad + 1)

    def row(crop, title):
        photo = rgb[y0:y1, x0:x1] if crop else rgb
        width = 400
        height = round(photo.shape[0] * width / photo.shape[1])
        canvas = Image.new("RGB", (len(entries) * width, height + 115), "white")
        draw = ImageDraw.Draw(canvas)
        draw.text((10, 8), title, fill="black", font=font)
        for i, (title, mask, key) in enumerate(entries):
            pixels = photo.copy()
            if mask is not None:
                m = mask[y0:y1, x0:x1] if crop else mask
                pixels[m] = (.48 * pixels[m] + .52 * np.array([0, 220, 255])).astype(np.uint8)
            draw.text((i * width + 8, 42), title, fill="black", font=font)
            if key:
                values = metrics[key]
                draw.text((i * width + 8, 75),
                          f"IoU {values['iou'] * 100:.2f}% / 召回 {values['recall'] * 100:.2f}%",
                          fill="black", font=font)
            canvas.paste(Image.fromarray(pixels).resize((width, height)), (i * width, 115))
        return canvas

    whole = row(False, label + "固定候选对照 · 同一留出照片，全图计分")
    detail = row(True, "局部放大 · 青色为预测成员投影")
    panel = Image.new("RGB", (whole.width, whole.height + detail.height), "white")
    panel.paste(whole, (0, 0))
    panel.paste(detail, (0, whole.height))
    panel.save(output / "before-after.jpg", quality=95)
    delta = rgb.copy()
    recovered = masks["after"] & ~masks["before"] & foreground & ~uncertain
    lost = masks["before"] & ~masks["after"] & foreground & ~uncertain
    added = masks["after"] & ~masks["before"] & ~foreground & ~uncertain
    for mask, color in ((recovered, [30, 220, 90]), (lost, [255, 50, 50]), (added, [220, 50, 220])):
        delta[mask] = (.25 * delta[mask] + .75 * np.array(color)).astype(np.uint8)
    detail = Image.fromarray(delta[y0:y1, x0:x1])
    detail = detail.resize((1000, round(detail.height * 1000 / detail.width)))
    panel = Image.new("RGB", (1000, detail.height + 80), "white")
    ImageDraw.Draw(panel).text((10, 15), "绿色：救回真实表面  红色：新增漏失  紫色：新增误收",
                              fill="black", font=font)
    panel.paste(detail, (0, 80))
    panel.save(output / "surface-changes.jpg", quality=95)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host-root", type=Path, default=Path("/home/hust/3dgs-research"))
    parser.add_argument("--source", type=Path, default=Path("/home/hust/3dgs-research/validation/20261014-0017"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--historical-g2", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)

    def resolve(path):
        for prefix, local in [
            ("/root/autodl-tmp/saga/", "cloud-root/autodl-tmp/saga"),
            ("/saga-validation/", "validation"),
        ]:
            if str(path).startswith(prefix):
                return args.host_root / local / str(path)[len(prefix):]
        return Path(path)

    historical_g2 = args.historical_g2 or args.host_root / (
        "cloud-root/autodl-tmp/saga/artifacts/dev2-object-scope-v2-20260909/"
        "c4-v1-mask-transfer-01/old_saved")
    plan = read(args.source / "plan.json")
    cases = [next(c for c in plan["local_cases"] if c["case_id"] == cid) for cid in CASES]
    banks, xyz, current_scene = {}, None, None
    for case in cases:
        if current_scene != case["scene_id"]:
            spec = read(resolve(plan["bindings"][case["scene_id"]]["spec"]["path"]))
            xyz = xyz_from_ply(resolve(spec["point_cloud_path"]))
            current_scene = case["scene_id"]
        bank = read(args.source / "category/local" / case["case_id"] / "bank.json")
        banks[case["case_id"]] = bank
        select_case(case, bank, plan, args.source, args.output / case["case_id"],
                    resolve, xyz, historical_g2)
    del xyz
    write(args.output / "decisions-frozen.json", dict(
        cases=list(CASES), evaluation_read=False, training=False, gpu=False,
        source=str(args.source), historical_g2=str(historical_g2),
    ))
    results = {
        case["case_id"]: evaluate_case(case, banks[case["case_id"]], plan,
                                      args.output / case["case_id"], resolve, historical_g2)
        for case in cases
    }
    write(args.output / "summary.json", {
        key: dict(label=CASES[key], metrics=value["metrics"], recovery=value["recovery"],
                  old_selected=value["selection"]["old_selected"],
                  new_selected=value["selection"]["new_selected"],
                  foreground_domains=value["selection"]["foreground_domains"])
        for key, value in results.items()
    })


if __name__ == "__main__":
    main()

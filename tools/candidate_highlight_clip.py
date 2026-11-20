#!/usr/bin/env python3
"""Highlight/outline exact member region on full RGB, then CLIP.

Two variants:
  outline - red contour only, context untouched
  fill    - red semi-transparent fill + contour

Members are the actual Gaussian cuts, not mask bboxes.  GT is evaluation-only.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--scene-root", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--clip-root", type=Path, default=Path("/mnt/data/3dgs-research/project/work/scale/models/clip"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from category_priors.taxonomy import load_taxonomy
    from postprocess import _load_cameras
    from tools.clip_name import import_clip
    from tools.host_candidate_cut import load_xyz, project
    from tools.tail_recovery import build_args

    clip = import_clip()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _ = clip.load("ViT-B/32", device=device, download_root=str(args.clip_root))
    canonical = [str(n) for n in load_taxonomy().canonical_classes]
    templates = ("a photo of a {}", "a photo of the {} in a room", "a small {}",
                 "a close-up photo of a {}", "a {} on a surface")
    with torch.no_grad():
        text = []
        for name in canonical:
            enc = model.encode_text(clip.tokenize([t.format(name) for t in templates]).to(device))
            enc = enc / enc.norm(dim=-1, keepdim=True)
            avg = enc.mean(0)
            text.append(avg / avg.norm())
        text = torch.stack(text)

    root = args.scene_root.resolve()
    xyz = load_xyz(root / "output_models/point_cloud/iteration_30000/scene_point_cloud.ply")
    cameras = _load_cameras(build_args(root))
    rows = json.loads(args.ledger.read_text())["rows"]
    out = []
    for row in rows:
        members_file = row.get("members_file")
        members_dir = row.get("members_dir")
        path = Path(members_dir) / members_file if members_file and members_dir else None
        if path is None or not path.is_file():
            out.append({**row, "outline_top1": None, "fill_top1": None, "highlight_error": "no_members"})
            continue
        members = np.load(path)["members"].astype(np.int64)
        points = xyz[members]
        preferred = {cam.image_name: cam for cam in cameras}.get(str(row.get("frame", "")))
        candidates = ([preferred] if preferred else []) + [cam for cam in cameras if cam is not preferred]
        best = None
        for camera in candidates:
            u, v, front = project(camera, points)
            inside = front & (u >= 0) & (u < camera.image_width) & (v >= 0) & (v < camera.image_height)
            count = int(inside.sum())
            if count < 5:
                continue
            if best is None or count > best[0]:
                best = (count, camera, u[inside], v[inside])
            if count >= 0.8 * len(members) and camera is preferred:
                break
        if best is None:
            out.append({**row, "outline_top1": None, "fill_top1": None, "highlight_error": "not_visible"})
            continue
        count, camera, px, py = best
        side = max(96.0, min(640.0, 1.5 * max(float(np.ptp(px)), float(np.ptp(py)))))
        cx, cy = float(px.mean()), float(py.mean())
        x0, x1 = max(0, int(cx - side / 2)), min(camera.image_width, int(cx + side / 2))
        y0, y1 = max(0, int(cy - side / 2)), min(camera.image_height, int(cy + side / 2))
        if x1 - x0 < 32 or y1 - y0 < 32:
            out.append({**row, "outline_top1": None, "fill_top1": None, "highlight_error": "small_crop"})
            continue
        image = np.asarray(Image.open(args.images / f"{camera.image_name}.jpg").convert("RGB"))[y0:y1, x0:x1].copy()
        local = np.stack([px - x0, py - y0], 1).astype(np.int32)
        mask = np.zeros(image.shape[:2], np.uint8)
        if len(local) >= 3:
            hull = cv2.convexHull(local)
            cv2.fillPoly(mask, [hull], 1)
        else:
            for value in local:
                cv2.circle(mask, tuple(value), 2, 1, -1)
        mask = cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=1)
        kernel = np.ones((3, 3), np.uint8)
        outline = cv2.subtract(mask, cv2.erode(mask, kernel, iterations=1))
        outline_img = image.copy()
        outline_img[outline.astype(bool)] = (255, 0, 0)
        fill_img = image.copy()
        fill_img[mask.astype(bool)] = (0.65 * fill_img[mask.astype(bool)] + 0.35 * np.array([255, 0, 0])).astype(np.uint8)
        results = {}
        for name, canvas in (("outline", outline_img), ("fill", fill_img)):
            resized = np.asarray(Image.fromarray(canvas).resize((224, 224), Image.BICUBIC))
            tensor = torch.from_numpy(resized).permute(2, 0, 1).float().to(device) / 255.0
            mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=device).view(3, 1, 1)
            std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=device).view(3, 1, 1)
            tensor = (tensor - mean) / std
            with torch.no_grad():
                emb = model.encode_image(tensor.unsqueeze(0))
                emb = emb / emb.norm(dim=-1, keepdim=True)
                sim = (text @ emb.T).flatten().float().cpu().numpy()
            order = np.argsort(-sim)
            results[name] = {
                "top1": canonical[int(order[0])],
                "top3": [[canonical[int(i)], round(float(sim[i]), 4)] for i in order[:3]],
                "cosine": round(float(sim[order[0]]), 4),
            }
        out.append({**row, "outline_top1": results["outline"]["top1"], "outline_top3": results["outline"]["top3"],
                    "fill_top1": results["fill"]["top1"], "fill_top3": results["fill"]["top3"],
                    "highlight_frame": camera.image_name, "highlight_visible": count,
                    "highlight_box": [x0, y0, x1, y1]})
        print(row.get("source"), row.get("frame"), row.get("best_target"),
              "outline", results["outline"]["top1"], "fill", results["fill"]["top1"], flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"rows": out, "note": "exact members highlight/outline + CLIP; no GT"}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"rows": len(out)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

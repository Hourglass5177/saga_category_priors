#!/usr/bin/env python3
"""Full-context CLIP around a candidate's projected 3D centroid (no mask cutout)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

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
    from tools.host_candidate_cut import project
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

    camera_args = build_args(args.scene_root)
    camera_args.data_device = "cpu"
    cameras = _load_cameras(camera_args)
    by_name = {cam.image_name: cam for cam in cameras}
    ledger = json.loads(args.ledger.read_text())
    rows = ledger.get("rows", [])
    out = []
    for row in rows:
        frame = str(row.get("frame", ""))
        camera = by_name.get(frame)
        image_path = args.images / f"{frame}.jpg"
        if camera is None or not image_path.is_file():
            out.append({**row, "context_top1": None, "context_top3": [], "context_error": "missing_camera_or_image"})
            continue
        center = np.asarray(row["centroid"], dtype=float).reshape(1, 3)
        x, y, front = project(camera, center)
        if not bool(front[0]):
            out.append({**row, "context_top1": None, "context_top3": [], "context_error": "behind_camera"})
            continue
        extent = float(row.get("extent_m", 0.0) or 0.0)
        side = max(96.0, min(512.0, 3.0 * 300.0 * max(extent, 0.1)))
        xx, yy = float(x[0]), float(y[0])
        x0, x1 = max(0, int(xx - side / 2)), min(camera.image_width, int(xx + side / 2))
        y0, y1 = max(0, int(yy - side / 2)), min(camera.image_height, int(yy + side / 2))
        if x1 - x0 < 32 or y1 - y0 < 32:
            out.append({**row, "context_top1": None, "context_top3": [], "context_error": "small_crop"})
            continue
        image = Image.open(image_path).convert("RGB").crop((x0, y0, x1, y1)).resize((224, 224), Image.BICUBIC)
        tensor = torch.from_numpy(np.asarray(image)).permute(2, 0, 1).float().to(device) / 255.0
        mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=device).view(3, 1, 1)
        std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=device).view(3, 1, 1)
        tensor = (tensor - mean) / std
        with torch.no_grad():
            emb = model.encode_image(tensor.unsqueeze(0))
            emb = emb / emb.norm(dim=-1, keepdim=True)
            sim = (text @ emb.T).flatten().float().cpu().numpy()
        order = np.argsort(-sim)
        out.append({**row, "context_top1": canonical[int(order[0])],
                    "context_top3": [[canonical[int(i)], round(float(sim[i]), 4)] for i in order[:3]],
                    "context_cosine": round(float(sim[order[0]]), 4),
                    "context_box": [x0, y0, x1, y1]})
        print(frame, row.get("best_target"), "->", canonical[int(order[0])], round(float(sim[order[0]]), 3), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"rows": out, "note": "full context CLIP; no GT"}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"rows": len(out)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

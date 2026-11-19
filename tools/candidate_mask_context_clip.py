#!/usr/bin/env python3
"""Full-context CLIP around a candidate's 2D mask bbox, without CUDA camera loading."""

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
    parser.add_argument("--masks", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--clip-root", type=Path, default=Path("/mnt/data/3dgs-research/project/work/scale/models/clip"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from category_priors.taxonomy import load_taxonomy
    from tools.clip_name import import_clip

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

    rows = json.loads(args.ledger.read_text())["rows"]
    out = []
    for row in rows:
        frame = str(row.get("frame", ""))
        mask_id = row.get("mask_id")
        mask_path = args.masks / f"{frame}.npz"
        image_path = args.images / f"{frame}.jpg"
        if mask_id is None or not mask_path.is_file() or not image_path.is_file():
            out.append({**row, "context_top1": None, "context_top3": [], "context_error": "missing_mask_or_image"})
            continue
        mask = np.load(mask_path)["default"]
        selected = mask == int(mask_id)
        if selected.sum() < 10:
            out.append({**row, "context_top1": None, "context_top3": [], "context_error": "empty_mask"})
            continue
        ys, xs = np.where(selected)
        cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
        side = max(96.0, min(640.0, 2.0 * max(np.ptp(xs), np.ptp(ys))))
        x0, x1 = max(0, int(cx - side / 2)), min(mask.shape[1], int(cx + side / 2))
        y0, y1 = max(0, int(cy - side / 2)), min(mask.shape[0], int(cy + side / 2))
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
                    "context_cosine": round(float(sim[order[0]]), 4)})
        print(frame, row.get("best_target"), "->", canonical[int(order[0])], round(float(sim[order[0]]), 3), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"rows": out, "note": "full-context mask bbox CLIP; no GT"}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"rows": len(out)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

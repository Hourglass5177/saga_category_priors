"""Per-scene instance feature adaptation from class-agnostic masks.

The project's 32-D Gaussian features are trained per scene with class-agnostic masks;
a fixed cross-scene direction is unidentifiable (orthogonal channel transforms).  This
tool therefore adapts features **inside one scene only**, using that scene's own masks
as positives and nearby masks as hard negatives.  No ground truth is read.

The projection is small (32 -> hidden -> 32), trained with supervised contrastive loss
plus a margin between nearby mask prototypes.  It borrows the instance-contrastive
idea of OpenSplat3D (Piekenbrinck et al., arXiv:2506.07697) without retraining the
Gaussian field.

    python tools/feature_adapt.py --scene scene0100_00 \
        --masks $W/cropformer-data/scene0100_00/output/mask \
        --saga-root $S --output $W/outputs/feature-adapt-20261117/scene0100_00
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def build_masks(args):
    from tools.mc_backprojection import MaskSequence

    dataset = MaskSequence(args.scene, args.saga_root, args.masks, factor=1,
                           min_support=args.min_support, max_mask_area=args.max_mask_area,
                           priority="small", max_frames=args.max_frames,
                           depth_tolerance=0.15, overlap_limit=0.0)
    points = []
    centroids = []
    for frame in dataset.frame_list:
        info, _ = dataset.mask_info(frame)
        for mask_id, members in info.items():
            if not (args.min_support <= len(members) <= args.max_support):
                continue
            index = np.asarray(sorted(members), dtype=np.int64)
            points.append(index)
            centroids.append(dataset.xyz[index].mean(axis=0))
            if len(points) >= args.max_masks:
                break
        if len(points) >= args.max_masks:
            break
    if len(points) < 4:
        raise SystemExit(f"only {len(points)} usable masks in {args.scene}")
    return dataset.xyz, points, np.asarray(centroids, dtype=np.float64)


def sample_batch(points, centroids, rng, batch_masks: int, per_mask: int, hard_radius: float):
    """Anchor + nearby + random masks; SupCon is dominated by the hard group."""
    anchor = int(rng.integers(len(points)))
    distances = np.linalg.norm(centroids - centroids[anchor], axis=1)
    near = [int(index) for index in np.flatnonzero(distances <= hard_radius) if index != anchor]
    rng.shuffle(near)
    chosen = [anchor] + near[: batch_masks // 2]
    remaining = [index for index in range(len(points)) if index not in set(chosen)]
    rng.shuffle(remaining)
    chosen += remaining[: max(0, batch_masks - len(chosen))]
    features, labels = [], []
    for label, index in enumerate(chosen):
        members = points[index]
        take = rng.choice(members, size=min(per_mask, len(members)), replace=len(members) < per_mask)
        features.append(take)
        labels.append(np.full(len(take), label, dtype=np.int64))
    return np.concatenate(features), np.concatenate(labels), np.asarray(chosen)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--masks", type=Path, required=True)
    parser.add_argument("--saga-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--features", default="saga/contrastive_feature_point_cloud.ply")
    parser.add_argument("--min-support", type=int, default=40)
    parser.add_argument("--max-support", type=int, default=50000)
    parser.add_argument("--max-mask-area", type=float, default=0.25)
    parser.add_argument("--max-masks", type=int, default=1200)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--batch-masks", type=int, default=24)
    parser.add_argument("--per-mask", type=int, default=64)
    parser.add_argument("--hard-radius", type=float, default=0.6)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--margin", type=float, default=0.2)
    parser.add_argument("--lambda-margin", type=float, default=0.2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    import torch
    import torch.nn.functional as F
    from torch import nn

    from tools.scale_adaptive_cluster import FEATURE_PREFIX, read_ply_features

    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    xyz, points, centroids = build_masks(args)
    features = read_ply_features(args.saga_root / args.scene / args.features, FEATURE_PREFIX)
    features = features / np.maximum(np.linalg.norm(features, axis=1, keepdims=True), 1e-8)
    device = torch.device(args.device)

    class Projection(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(features.shape[1], args.hidden),
                                     nn.GELU(), nn.Linear(args.hidden, features.shape[1]))

        def forward(self, values):
            return F.normalize(self.net(values), dim=1)

    model = Projection().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    batch_features = torch.from_numpy(features.astype(np.float32)).to(device)
    history = []
    started = time.time()
    for step in range(args.steps):
        indices, labels_np, chosen = sample_batch(points, centroids, rng, args.batch_masks,
                                                   args.per_mask, args.hard_radius)
        labels = torch.from_numpy(labels_np).to(device)
        embeddings = model(batch_features[indices])
        similarity = embeddings @ embeddings.T / args.temperature
        same = labels[:, None] == labels[None, :]
        logits = similarity - similarity.max(dim=1, keepdim=True).values
        log_prob = logits - torch.log(torch.exp(logits).sum(dim=1, keepdim=True))
        positive_count = same.sum(dim=1).clamp(min=1)
        contrastive = -(log_prob * same).sum(dim=1) / positive_count
        contrastive = contrastive.mean()
        # Margin between prototypes of nearby masks: push different masks apart.
        unique = torch.unique(labels)
        prototypes = torch.stack([embeddings[labels == value].mean(dim=0) for value in unique])
        prototypes = F.normalize(prototypes, dim=1)
        proto_sim = prototypes @ prototypes.T
        different = ~torch.eye(len(unique), dtype=torch.bool, device=device)
        margin_loss = F.relu(proto_sim[different] - args.margin).pow(2).mean()
        loss = contrastive + args.lambda_margin * margin_loss
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % 50 == 0:
            history.append({"step": step, "loss": float(loss.detach().cpu()),
                            "contrastive": float(contrastive.detach().cpu()),
                            "margin": float(margin_loss.detach().cpu())})

    model.eval()
    adapted = []
    with torch.no_grad():
        for start in range(0, len(features), 200_000):
            block = torch.from_numpy(features[start:start + 200_000].astype(np.float32)).to(device)
            adapted.append(model(block).cpu().numpy())
    adapted = np.concatenate(adapted, axis=0)
    args.output.mkdir(parents=True, exist_ok=True)
    np.save(args.output / "adapted_features.npy", adapted.astype(np.float32))
    torch.save(model.state_dict(), args.output / "projection.pt")
    report = {"scene": args.scene, "masks": len(points), "points": int(len(features)),
              "steps": args.steps, "seconds": round(time.time() - started, 2),
              "history": history, "features": args.features, "masks_dir": str(args.masks)}
    (args.output / "train.json").write_text(json.dumps(report, ensure_ascii=False, indent=1),
                                           encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("scene", "masks", "steps", "seconds")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

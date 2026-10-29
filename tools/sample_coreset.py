"""Choose the 10k clustering points by feature-space coverage instead of at random.

The tail dies at clustering because the sample is uniform over 1.37 million
Gaussians: the 28 low-support instances receive 1.2-22.3 points (median 6.3), and
``min_cluster_size=10`` therefore drops most of them. Raising the budget is not an
option -- 10k already needs a 10k x 10k distance matrix (~800 MB).

So change *which* points are sampled. A k-means coreset over the 32-d instance
features gives every feature mode representation proportional to its variety, not
to how many Gaussians happen to sit nearby. Small objects are exactly the modes
that uniform sampling under-represents.

Two arms share the code:

* ``density``  -- pick the clusters whose centroid is best covered (generic);
* ``tail``     -- 70% of the budget by density, 30% by how much the cluster looks
  like one of the rare classes from ``evaluation_strata.json`` (class prior).

    python tools/sample_coreset.py --contrastive <scene>/saga/contrastive_feature_point_cloud.ply \
        --labels <scene>/saga/labels/label_features.pt --count 10000 --mode density
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def load_features(path: Path) -> np.ndarray:
    """Read the 32-d per-Gaussian features out of the contrastive PLY."""
    import sys

    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    import torch
    from scene.gaussian_model_ff import FeatureGaussianModel

    model = FeatureGaussianModel(32, 32)
    model.load_ply(str(path))
    return model.get_point_features.detach().cpu().float().numpy()


def cluster_scores(features: np.ndarray, clusters: int, seed: int = 0):
    """Return (distance to nearest member, member index per cluster)."""
    from sklearn.cluster import MiniBatchKMeans

    model = MiniBatchKMeans(n_clusters=int(clusters), random_state=int(seed),
                            batch_size=8192, n_init=3, max_iter=100)
    model.fit(features)
    labels = model.labels_
    distance = np.linalg.norm(features - model.cluster_centers_[labels], axis=1)
    nearest = np.full(int(clusters), -1, dtype=np.int64)
    order = np.argsort(distance)
    for index in order:
        cluster = int(labels[index])
        if nearest[cluster] < 0:
            nearest[cluster] = int(index)
    return distance, nearest, labels


def coreset_mask(features: np.ndarray, count: int, seed: int = 0) -> np.ndarray:
    """Generic coreset: keep the best-covered cluster representatives."""
    _, nearest, _ = cluster_scores(features, count, seed)
    mask = np.zeros(len(features), dtype=bool)
    mask[nearest[nearest >= 0]] = True
    return mask


def tail_mask(features: np.ndarray, tail_score: np.ndarray, count: int,
              uniform_fraction: float = 0.7, seed: int = 0) -> np.ndarray:
    """Coreset that spends part of the budget on tail-like feature modes."""
    distance, nearest, labels = cluster_scores(features, count, seed)
    order = np.argsort(distance)
    seen = np.zeros(len(features), dtype=bool)
    chosen = []
    generic_quota = int(round(count * float(uniform_fraction)))
    for index in order:
        if len(chosen) >= generic_quota:
            break
        point = int(index)
        cluster = int(labels[point])
        if seen[cluster]:
            continue
        seen[cluster] = True
        chosen.append(nearest[cluster])
    # score every cluster by its mean tail similarity, then fill the rest of the
    # budget from the highest scoring clusters not yet represented.
    scores = np.zeros(count, dtype=np.float64)
    np.add.at(scores, labels, tail_score)
    counts = np.bincount(labels, minlength=count).astype(np.float64)
    scores = scores / np.maximum(counts, 1)
    remaining = [c for c in np.argsort(-scores) if not seen[c]]
    for cluster in remaining:
        if len(chosen) >= count:
            break
        if nearest[cluster] < 0:
            continue
        chosen.append(int(nearest[cluster]))
    mask = np.zeros(len(features), dtype=bool)
    mask[np.asarray(chosen, dtype=np.int64)] = True
    return mask


def tail_similarity(semantic: np.ndarray, text: np.ndarray, tail_index: list[int]) -> np.ndarray:
    """Max cosine between each Gaussian's semantic feature and the rare classes."""
    import torch
    import torch.nn.functional as F

    normalised = F.normalize(torch.from_numpy(semantic).float(), dim=-1).numpy()
    table = F.normalize(torch.from_numpy(text).float(), dim=-1).numpy()
    scores = normalised @ table[list(tail_index)].T
    return scores.max(axis=1)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--contrastive", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--count", type=int, default=10000)
    parser.add_argument("--mode", choices=("density", "tail"), default="density")
    parser.add_argument("--uniform-fraction", type=float, default=0.7)
    parser.add_argument("--strata", type=Path,
                        default=Path(__file__).resolve().parents[1] / "category_priors/evaluation_strata.json")
    parser.add_argument("--classes", required=True, help="comma separated 32-class order")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    import torch
    import torch.nn.functional as F

    features = load_features(args.contrastive)
    if args.mode == "density":
        mask = coreset_mask(features, args.count)
    else:
        semantic_path = args.contrastive.with_name("contrastive_feature_point_cloud.ply")
        model_semantics = None
        from scene.gaussian_model_ff import FeatureGaussianModel
        model = FeatureGaussianModel(32, 32)
        model.load_ply(str(semantic_path))
        semantics = model.get_point_semantic_features.detach().cpu().float().numpy()
        text = torch.as_tensor(torch.load(str(args.labels), map_location="cpu")).float().numpy()
        strata = json.loads(args.strata.read_text(encoding="utf-8"))
        classes = [name.strip() for name in args.classes.split(",")]
        index = {name: position for position, name in enumerate(classes)}
        tail_index = [index[name] for name in strata["tail_classes"]["names"] if name in index]
        scores = tail_similarity(semantics, text, tail_index)
        mask = tail_mask(features, scores, args.count, args.uniform_fraction)
    np.save(args.output, mask)
    print(json.dumps({"gaussians": int(len(features)), "sampled": int(mask.sum()),
                      "mode": args.mode}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

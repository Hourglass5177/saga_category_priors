"""Rescue small objects that the clusterer threw away as noise.

The original motivation for this whole line was concrete: a single clustering resolution
treats small objects as noise. Everything we tried afterwards went the other way round --
using the priors to *reject* or to *generate* instances -- and all of it failed. This tool
does the additive version that the motivation actually implies:

    points the clusterer left as -1 are grouped into compact blobs;
    a blob the rule accepts is kept as a new instance, nothing is ever removed.

The acceptance rule is the part the experiment varies. ``union`` is the original rule: keep
the blob when its longest axis is within ``--max-ratio`` of *some* class's typical axis,
i.e. ``L ∈ ⋃_c [s_c/R, R·s_c]``. That set does not change when the class <-> size pairing
is permuted -- every size is still in the union -- so it cannot test whether a class's
visual evidence and its size agree. ``class`` makes the two kinds of evidence meet inside
one class:

    S(b) = Σ_c q_c(b) · h(|log L_b − log s_c|)

with ``q_c(b)`` the blob's CLIP class distribution (computed from the photographs, never
from ground truth) and ``h`` the same window the union rule uses: 1 inside
``--max-ratio``, else 0. The blob is accepted when the CLIP top-1 class sits inside that
window, or when the compatible classes carry at least ``--class-threshold`` of the mass.

The four arms differ by that one rule:

    none     no size at all: every blob over --min-points and --max-aspect (audit arm A)
    union    any class's size fits (arm B, the rule above)
    class    class evidence and size evidence must agree (arm C)
    shuffle  same rule and same sizes, class <-> size pairing permuted by --seed (arm D)

``--clip-scores`` is a pre-computed file keyed by the blob ids this tool writes into
``instances[...]["rescue_blob"]``:

    {"<scene>": {"<blob_id>": {"classes": [...], "scores": [...]}}}

Blobs are numbered by centroid ``(x, y, z)``, so a score file lines up across runs that use
the same ``--link`` and ``--min-points`` (the two parameters that define a blob). The file
is made without ground truth by ``tools/clip_name.py --mode candidate --scores-out``, run on
a ``--size-mode none`` pass of this tool with the same two values: that pass keeps every
candidate blob, so everything ``class`` could keep has a score. Without the file, ``class``
and ``shuffle`` fall back to ``union`` and say so.

    python tools/noise_rescue.py --predictions ../outputs/tile0.8_clip \
        --scenes ../scratch/scenes6f.json --size-mode class \
        --clip-scores ../outputs/clip_scores.json --out ../outputs/rescued
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from category_priors.evaluator import load_ply_xyz  # noqa: E402
from tools.class_scale_cluster import prior_name, prior_scales  # noqa: E402
from tools.seed_proposer import pca_extents  # noqa: E402

DEFAULT_ROOT = Path(
    "/mnt/data/3dgs-research/project/cloud-root/autodl-tmp/saga/data/scannet-saga"
)
POINT_CLOUD = "output_models/point_cloud/iteration_30000/scene_point_cloud.ply"
SIZE_MODES = ("none", "union", "class", "shuffle", "fragment")


def fragment_window(model: dict, class_name: str, support: int) -> tuple[float, float] | None:
    """Mean and width of log-fragment-size minus log-whole-size for a piece this small.

    A complete object is the wrong reference for a fragment: a connected piece covering half of
    an object only spans about half of it. The piece's own support estimates that fraction,
    which then selects the conditional window.
    """
    entry = (model.get("classes") or {}).get(class_name)
    if entry is None:
        return None
    typical = float(entry.get("n_support") or 0.0)
    if typical <= 0:
        return None
    fraction = min(1.0, max(0.25, float(support) / typical))
    buckets = entry.get("v") or {}
    if not buckets:
        return None
    closest = min(buckets, key=lambda key: abs(float(key) - fraction))
    bucket = buckets[closest]
    return float(bucket["mu"]), float(max(bucket["sigma"], 1e-3))


def blob_labels(xyz: np.ndarray, link: float, min_points: int) -> np.ndarray:
    """Connected components of the noise points, merged when closer than ``link``."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    if not len(xyz):
        return np.zeros(0, dtype=np.int64)
    pairs = cKDTree(xyz).query_pairs(link, output_type="ndarray")
    if len(pairs):
        graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])),
                           shape=(len(xyz), len(xyz)))
    else:
        graph = coo_matrix((len(xyz), len(xyz)))
    count, labels = connected_components(graph, directed=False)
    sizes = np.bincount(labels, minlength=count)
    labels[sizes[labels] < min_points] = -1
    return labels.astype(np.int64)


def ordered_blobs(points: np.ndarray, link: float, min_points: int) -> list[np.ndarray]:
    """The blobs of ``points``, numbered by centroid ``(x, y, z)`` lexicographically.

    The position in this list is the blob id written as ``rescue_blob``; a CLIP score file
    is keyed by it, so the order must not follow whatever order ``scipy`` labelled the
    components in. The first point index breaks an exact centroid tie, which makes the
    order total: the same ``--link`` and ``--min-points`` give the same numbering on every
    run.
    """
    labels = blob_labels(points, link, min_points)
    pieces = [np.flatnonzero(labels == value) for value in np.unique(labels) if value >= 0]
    if not pieces:
        return []
    centres = np.stack([points[piece].mean(axis=0) for piece in pieces])
    starts = np.asarray([piece[0] for piece in pieces], dtype=np.int64)
    order = np.lexsort((starts, centres[:, 2], centres[:, 1], centres[:, 0]))
    return [pieces[index] for index in order]


def clip_distribution(entry: dict) -> tuple[list[str], np.ndarray]:
    """One blob's class distribution ``q_c`` from the score file.

    A scoring pass may store cosine similarities rather than probabilities; normalising is
    enough when they are non-negative, and a softmax is the fallback for a signed vector.
    """
    names = [str(name) for name in entry["classes"]]
    values = np.asarray(entry["scores"], dtype=np.float64)
    if len(names) != len(values) or not len(values):
        raise ValueError(f"clip scores: {len(names)} classes but {len(values)} scores")
    if np.all(values >= 0.0) and values.sum() > 0.0:
        return names, values / values.sum()
    shifted = np.exp(values - values.max())
    return names, shifted / shifted.sum()


def class_spread(path: Path) -> dict[str, float]:
    """Per-class width of the size prior, in log metres on the longest axis.

    The priors were fitted with ``log_dimensions_std``, so a narrow class (cups) and a wide one
    (cabinets) do not share one tolerance any more. Classes without the field are left out and
    the caller falls back to the median width.
    """
    # read the file directly: FusionPriors does not carry log_dimensions_std, so going
    # through it would silently return nothing and the gaussian mode would equal the binary one
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = payload.get("log_dimensions_std")
    names = payload.get("class_names") or []
    if not rows or not names:
        return {}
    spread = {}
    for name, row in zip(names, np.atleast_2d(np.asarray(rows, dtype=float))):
        spread[str(name).lower()] = float(np.max(row))
    return spread


def size_compatibility(longest: float, names: list[str], table: dict[str, float],
                       max_ratio: float, spread: dict[str, float] | None = None,
                       sigma_floor: float = 0.15, fragment: dict | None = None,
                       support: int = 0) -> np.ndarray:
    """``h(|log L_b − log s_c|)``: 1 when class ``c``'s size covers the blob, else 0.

    ``table`` is the class -> typical longest axis mapping; a class the priors never
    measured has no size to agree with, so it scores 0 instead of borrowing another's.
    """
    limit = float(np.log(max(max_ratio, 1.0)))
    compatible = np.zeros(len(names), dtype=np.float64)
    for position, name in enumerate(names):
        scale = table.get(prior_name(name))
        if scale is None:
            continue
        distance = abs(np.log(max(longest, 1e-6) / max(scale, 1e-6)))
        if fragment is not None:
            window = fragment_window(fragment, prior_name(name), support)
            if window is not None:
                mu, sigma = window
                # compare against how big a *piece* of this class should be, not the whole
                distance = abs(np.log(max(longest, 1e-6)) - np.log(max(scale, 1e-6)) - mu)
                compatible[position] = float(np.exp(-(distance ** 2) / (2.0 * sigma ** 2)))
                continue
        if spread is None:
            compatible[position] = 1.0 if distance <= limit else 0.0
        else:
            sigma = max(float(spread.get(prior_name(name), sigma_floor)), sigma_floor)
            compatible[position] = float(np.exp(-(distance ** 2) / (2.0 * sigma ** 2)))
    return compatible


def class_acceptance(q: np.ndarray, compatible: np.ndarray, threshold: float,
                     soft: bool = False) -> bool:
    """Accept when the CLIP top-1 class is size-compatible, or S(b) reaches ``threshold``.

    With the binary ``h`` of the current rule, "the CLIP argmax agrees with the
    compatibility argmax" is exactly "the CLIP top-1 class sits inside the size window".
    ``S(b)`` is the mass the compatible classes carry, the softer reading of the same rule.
    """
    if soft:
        # a soft window is meant to be summed, not gated: keeping the old "top-1 must be
        # compatible" rule would throw away every blob whose best class sits near the edge
        return float(q @ compatible) >= threshold
    top1 = int(np.argmax(q))
    return bool(compatible[top1] > 0.0) or float(q @ compatible) >= threshold


def shuffle_scales(scales: dict[str, float], classes: list[str], seed: int) -> dict[str, float]:
    """The same sizes with the class <-> size pairing permuted (mismatched-prior arm).

    Only the classes the CLIP table knows are permuted, so the multiset of sizes they share
    stays exactly the same -- every size is still in play, only its owner changes.
    """
    keys = sorted({prior_name(name) for name in classes if prior_name(name) in scales})
    if not keys:
        return dict(scales)
    values = np.asarray([scales[key] for key in keys], dtype=np.float64)
    order = np.random.default_rng(seed).permutation(len(keys))
    return {**scales, **dict(zip(keys, values[order].tolist()))}


def rescue_scene(payload: dict, xyz: np.ndarray, scales: dict[str, float], *,
                 mode: str = "union", scores: dict | None = None,
                 max_ratio: float = 3.0, max_aspect: float = 3.0, min_gap: float = 0.0,
                 link: float = 0.03, min_points: int = 20, threshold: float = 0.5,
                 spread: dict[str, float] | None = None, sigma_floor: float = 0.15,
                 fragment: dict | None = None,
                 max_support: int = 0, max_extent: float = 0.0,
                 seed: int = 0) -> tuple[dict, dict]:
    """Rescue the noise blobs of one scene under the chosen size rule.

    ``scores`` maps this scene's blob ids to their CLIP distributions; it is what ``class``
    and ``shuffle`` read, and the only thing ``none`` uses to name a blob when it is there.
    The payload is modified in place and returned with a count report.
    """
    if mode not in SIZE_MODES:
        raise ValueError(f"unknown size mode: {mode}")
    labels = np.asarray(payload["point_labels"], dtype=np.int64)
    noise = np.flatnonzero(labels < 0)
    table = scales
    if mode == "shuffle":
        vocabulary = sorted({str(name) for entry in (scores or {}).values()
                             for name in entry["classes"]})
        table = shuffle_scales(scales, vocabulary, seed)
    log_ratio = float(np.log(max(max_ratio, 1.0)))
    assigned_tree = None
    if min_gap > 0 and np.any(labels >= 0):
        from scipy.spatial import cKDTree
        assigned_tree = cKDTree(xyz[labels >= 0])
    next_id = int(labels.max()) + 1 if len(labels) else 0
    report = {"noise": int(len(noise)), "blobs": 0, "rescued": 0, "rejected_aspect": 0,
              "rejected_rule": 0, "rejected_gap": 0, "unscored": 0,
              "rejected_support": 0, "rejected_extent": 0}
    for blob_id, local in enumerate(ordered_blobs(xyz[noise], link, min_points)):
        members = noise[local]
        report["blobs"] += 1
        extents = np.sort(pca_extents(xyz[members]))[::-1]
        longest = float(extents[0])
        aspect = float(extents[0] / max(extents[1], 1e-6))
        if aspect > max_aspect:
            report["rejected_aspect"] += 1
            continue          # a sliver is surface debris, not a small object
        if max_support > 0 and len(members) > max_support:
            report["rejected_support"] += 1
            continue          # a 20k-point blob is background, not a small object
        if max_extent > 0 and longest > max_extent:
            report["rejected_extent"] += 1
            continue
        entry = (scores or {}).get(str(blob_id))
        naming = "none"
        if mode == "none":
            # no size at all: the class name may still come from the photographs
            if entry is None:
                name = "object"
            else:
                names, q = clip_distribution(entry)
                name = names[int(np.argmax(q))]
                naming = "clip"
        elif mode == "union":
            # the class whose typical longest axis is closest in log-ratio to this blob
            ratios = {key: abs(np.log(max(longest, 1e-6) / max(scale, 1e-6)))
                      for key, scale in scales.items()}
            best = min(ratios, key=ratios.get) if ratios else None
            if best is None or ratios[best] > log_ratio:
                report["rejected_rule"] += 1
                continue
            name = best
            naming = "size"
        else:
            if entry is None:
                report["unscored"] += 1
                continue
            names, q = clip_distribution(entry)
            compatible = size_compatibility(longest, names, table, max_ratio, spread,
                                            sigma_floor, fragment, len(members))
            if not class_acceptance(q, compatible, threshold,
                                    spread is not None or fragment is not None):
                report["rejected_rule"] += 1
                continue
            # the size rule decides *whether* to keep the blob; the name is what the pictures
            # say. Mixing the size compatibility into the argmax let the prior overrule the
            # image, e.g. a speaker was kept but renamed switch because switch fitted its size.
            name = names[int(np.argmax(q))]
            naming = "clip"
        if assigned_tree is not None:
            # a blob hugging an existing instance is its debris, not a missed object
            gap, _ = assigned_tree.query(xyz[members[:: max(1, len(members) // 64)]],
                                         k=1, workers=-1)
            if float(np.min(gap)) < min_gap:
                report["rejected_gap"] += 1
                continue
        labels[members] = next_id
        payload["instances"][str(next_id)] = {
            "class": name, "rescue": "noise", "support": int(len(members)),
            "naming": naming, "rescue_blob": blob_id}
        next_id += 1
        report["rescued"] += 1
    if len(noise):
        payload["point_labels"] = labels.tolist()
    payload["noise_rescue"] = {"size_mode": mode, "max_ratio": max_ratio,
                               "class_threshold": threshold, "seed": seed,
                               "blobs": report["blobs"], "rescued": report["rescued"]}
    return payload, report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--scenes", type=Path, required=True)
    parser.add_argument("--xyz-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--priors", type=Path,
                        default=ROOT / "configs/baseline/metric-priors-train-v2.json")
    parser.add_argument("--link", type=float, default=0.03, help="metres between noise points")
    parser.add_argument("--min-points", type=int, default=20)
    parser.add_argument("--max-ratio", type=float, default=3.0,
                        help="size window R: a class matches when the blob's longest axis is "
                             "within this factor of the class's typical longest axis")
    parser.add_argument("--max-aspect", type=float, default=3.0,
                        help="reject filaments: longest axis over middle axis above this")
    parser.add_argument("--fragment-model", type=Path, default=None,
                        help="fragment_model.py output; used by --size-mode fragment")
    parser.add_argument("--spread-mode", choices=("none", "gaussian"), default="none",
                        help="gaussian uses each class own log-size width instead of one ratio")
    parser.add_argument("--sigma-floor", type=float, default=0.15)
    parser.add_argument("--min-gap", type=float, default=0.0,
                        help="skip blobs closer than this to an already assigned instance")
    parser.add_argument("--size-mode", choices=SIZE_MODES, default="union",
                        help="none: no size (audit arm A); union: any class's size fits "
                             "(arm B); class: CLIP class and size must agree (arm C); "
                             "shuffle: same sizes, pairing permuted by --seed (arm D)")
    parser.add_argument("--clip-scores", type=Path, default=None,
                        help="pre-computed CLIP class distributions, no ground truth: "
                             '{"<scene>": {"<blob_id>": {"classes": [...], "scores": [...]}}}; '
                             "made by tools/clip_name.py --mode candidate --scores-out on a "
                             "--size-mode none pass with the same --link/--min-points")
    parser.add_argument("--class-threshold", type=float, default=0.5,
                        help="CLIP mass on size-compatible classes that accepts a blob when "
                             "its top-1 class is not compatible")
    parser.add_argument("--max-support", type=int, default=0,
                        help="reject blobs with more than this many Gaussians (0 = off)")
    parser.add_argument("--max-extent", type=float, default=0.0,
                        help="reject blobs whose longest axis exceeds this many metres "
                             "(0 = off)")
    parser.add_argument("--seed", type=int, default=0,
                        help="the class <-> size permutation of --size-mode shuffle")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    scales = prior_scales(args.priors)
    # one tolerance per class, from the priors own log-size width; none keeps the old ratio
    fragment = (json.loads(args.fragment_model.read_text(encoding="utf-8"))
                if args.fragment_model is not None and args.fragment_model.is_file() else None)
    if args.size_mode == "fragment" and fragment is None:
        print("warning: --size-mode fragment without --fragment-model; using class", file=sys.stderr)
    spread = class_spread(args.priors) if args.spread_mode == "gaussian" else None
    if spread is not None and not spread:
        print("warning: priors carry no log_dimensions_std, falling back to the ratio rule",
              file=sys.stderr)
        spread = None
    scores = {}
    if args.clip_scores is not None:
        scores = json.loads(args.clip_scores.read_text(encoding="utf-8"))
    mode = args.size_mode
    if mode in ("class", "shuffle") and not scores:
        print("warning: --size-mode class/shuffle without --clip-scores; using union",
              file=sys.stderr)
        mode = "union"
    scenes = json.loads(args.scenes.read_text(encoding="utf-8"))["scenes"]
    totals = {"noise": 0, "blobs": 0, "rescued": 0, "rejected_aspect": 0,
              "rejected_rule": 0, "rejected_gap": 0, "unscored": 0,
              "rejected_support": 0, "rejected_extent": 0}
    for scene in scenes:
        source = args.predictions / scene / "output.json"
        if not source.is_file():
            continue
        payload = json.loads(source.read_text(encoding="utf-8"))
        xyz = load_ply_xyz(args.xyz_root / scene / POINT_CLOUD)
        scene_scores = scores.get(scene)
        if mode in ("class", "shuffle") and not scene_scores:
            print(f"{scene}: no CLIP scores, every blob is left unrescued", file=sys.stderr)
        payload, report = rescue_scene(payload, xyz, scales, mode=mode,
                                       scores=scene_scores, max_ratio=args.max_ratio, spread=spread, fragment=fragment,
    sigma_floor=args.sigma_floor,
                                       max_aspect=args.max_aspect, min_gap=args.min_gap,
                                       link=args.link, min_points=args.min_points,
                                       threshold=args.class_threshold,
                                       max_support=args.max_support,
                                       max_extent=args.max_extent, seed=args.seed)
        if scene_scores and any(int(key) >= report["blobs"] for key in scene_scores):
            # a correct score file only names the blobs this enumeration produced
            print(f"{scene}: score ids outside this run's {report['blobs']} blobs; was the "
                  "file built with the same --link and --min-points?", file=sys.stderr)
        target = args.out / scene
        target.mkdir(parents=True, exist_ok=True)
        (target / "output.json").write_text(json.dumps(payload), encoding="utf-8")
        for key, value in report.items():
            totals[key] += value
        print(f"{scene}: noise={report['noise']} blobs={report['blobs']} "
              f"rescued={report['rescued']} aspect={report['rejected_aspect']} "
              f"rule={report['rejected_rule']} gap={report['rejected_gap']} "
              f"unscored={report['unscored']}", flush=True)

    print(json.dumps({"scenes": len(scenes), "size_mode": mode, **totals}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

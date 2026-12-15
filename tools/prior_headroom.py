"""Stage 5, step 0: is there room for a category prior on this baseline, and can the prior tell?

For one prediction directory, the instances a prior module would judge are listed:
``--judge small-classes`` (the teacher's small classes, baseline A = t1 B1) or
``--judge below-score`` (the detection-first additions of baseline B, all scored below the
base pipeline's 0.303). Each judged instance gets

* its truth: best same-class GT IoU on the evaluator's own vertex mapping (``tail_ap.load``);
  true = IoU >= 0.5 (also IoU >= 0.25 reported);
* its size-prior distance under the correct prior, three shuffled priors and the
  class-agnostic prior (``size_prior.PriorTable``, range gate: max |log ratio| / log tau,
  so the ranking does not depend on tau; chi2 d2 where the prior file allows it);
* two shape numbers (the teacher's "smoothness"): compactness = share of the largest
  3 cm-connected piece, and surface variation = median over points of l0 / (l0 + l1 + l2)
  of the 16-neighbour covariance. Each is turned into a distance |z| from a per-class
  reference (``--shape-ref``, GT objects of the dev scenes) and from the pooled reference.

``--oracle-out`` writes the predictions with every judged instance that is not true removed
(``--oracle-keep all`` keeps everything: must reproduce the baseline metrics).

Pre-registered use (stage 5 plan): H = oracle small mAP / baseline small mAP - 1 on ScanNet
dev; D = the correct prior's AUC beats the best of shuffle 0/1/2 and agnostic (ScanNet and
ScanNet++ dev pooled). Pick the baseline with the larger H among those with D and H >= 0.3,
else stop. A shape number enters the module only if its per-class AUC beats its pooled AUC.

    python tools/prior_headroom.py --predictions <dir> --gt <gt> --saga-root <root> \
        --scenes dev.json --judge below-score --priors <json> --shape-ref <json> \
        --records out.json [--oracle-out <dir>]
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PLY = "output_models/point_cloud/iteration_30000/scene_point_cloud.ply"
MODES = (("prior", 0), ("shuffle", 0), ("shuffle", 1), ("shuffle", 2), ("agnostic", 0))


def shape_numbers(points: np.ndarray) -> tuple[float, float]:
    """(compactness, surface variation); NaN when there are too few points."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    n = len(points)
    if n < 8:
        return float("nan"), float("nan")
    tree = cKDTree(points)
    pairs = tree.query_pairs(0.03, output_type="ndarray")
    graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    _, comp = connected_components(graph, directed=False)
    compact = float(np.bincount(comp).max() / n)
    k = min(16, n)
    _, idx = tree.query(points, k=k)
    nb = points[idx] - points[idx].mean(axis=1, keepdims=True)
    cov = np.einsum("nki,nkj->nij", nb, nb) / k
    eig = np.linalg.eigvalsh(cov)                      # ascending
    variation = eig[:, 0] / np.maximum(eig.sum(axis=1), 1e-12)
    return compact, float(np.median(variation))


def auc(score_true: np.ndarray, score_false: np.ndarray) -> float | None:
    """P(a true instance looks more plausible, i.e. has the smaller distance)."""
    a, b = np.asarray(score_true, float), np.asarray(score_false, float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if not len(a) or not len(b):
        return None
    allv = np.concatenate([a, b])
    order = allv.argsort(kind="mergesort")
    ranks = np.empty(len(allv))
    sorted_v = allv[order]
    i = 0
    while i < len(allv):                               # average ranks over ties
        j = i
        while j + 1 < len(allv) and sorted_v[j + 1] == sorted_v[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    r_b = ranks[len(a):].sum()                         # false ones should rank high (large distance)
    return float((r_b - len(b) * (len(b) + 1) / 2) / (len(a) * len(b)))


def make_shape_ref(args, classes) -> int:
    """Per-class shape reference from the GT objects of the given (dev) scenes: the Gaussians
    whose nearest GT vertex (<= 5 cm) is on the object. Appends raw values to ``--make-shape-ref``."""
    from scipy.spatial import cKDTree

    from category_priors.evaluator import load_ground_truth_npz, load_ply_xyz

    path = args.make_shape_ref
    data = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {"sources": [], "values": {}}
    for scene in json.loads(args.scenes.read_text(encoding="utf-8"))["scenes"]:
        coords, gt = load_ground_truth_npz(args.gt / f"{scene}.npz", scene)
        xyz = load_ply_xyz(args.saga_root / scene / PLY)
        dist, near = cKDTree(coords).query(xyz, k=1, distance_upper_bound=0.05, workers=-1)
        ok = np.isfinite(dist)
        owner = np.full(len(xyz), -1, np.int64)
        owner[ok] = gt.instance[near[ok]]
        sem = np.full(len(xyz), -1, np.int64)
        sem[ok] = gt.semantic[near[ok]]
        for inst in np.unique(gt.instance[gt.instance >= 0]):
            verts = gt.instance == inst
            if verts.sum() < args.min_region_size:
                continue
            cid = np.bincount(gt.semantic[verts][gt.semantic[verts] >= 0]).argmax() if (gt.semantic[verts] >= 0).any() else -1
            if cid < 0 or cid >= len(classes):
                continue
            pts = xyz[owner == inst]
            comp, var = shape_numbers(pts)
            if np.isfinite(comp):
                data["values"].setdefault(classes[cid], []).append([comp, var])
        print(scene, flush=True)
    data["sources"].append({"gt": str(args.gt), "scenes": str(args.scenes)})
    allv = np.array([v for vs in data["values"].values() for v in vs], float)
    data["compact"] = {"pooled": [float(allv[:, 0].mean()), float(allv[:, 0].std())], "class": {}}
    data["variation"] = {"pooled": [float(allv[:, 1].mean()), float(allv[:, 1].std())], "class": {}}
    for name, vs in data["values"].items():
        v = np.array(vs, float)
        if len(v) >= 3:                                 # too few objects: no class reference
            data["compact"]["class"][name] = [float(v[:, 0].mean()), float(v[:, 0].std())]
            data["variation"]["class"][name] = [float(v[:, 1].mean()), float(v[:, 1].std())]
    path.write_text(json.dumps(data), encoding="utf-8")
    print({k: len(v) for k, v in data["values"].items()})
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--gt", type=Path, required=True)
    parser.add_argument("--saga-root", type=Path, required=True)
    parser.add_argument("--scenes", type=Path, required=True)
    parser.add_argument("--judge", choices=("small-classes", "below-score"))
    parser.add_argument("--score-cut", type=float, default=0.3025)
    parser.add_argument("--priors", type=Path)
    parser.add_argument("--tau", type=float, default=3.0)
    parser.add_argument("--shape-ref", type=Path, default=None)
    parser.add_argument("--records", type=Path)
    parser.add_argument("--oracle-out", type=Path, default=None)
    parser.add_argument("--oracle-keep", choices=("true", "all"), default="true")
    parser.add_argument("--min-mapped", type=float, default=0.85)
    parser.add_argument("--min-region-size", type=int, default=100)
    parser.add_argument("--make-shape-ref", type=Path, default=None,
                        help="build/append the per-class shape reference from GT objects and exit")
    args = parser.parse_args()
    if args.make_shape_ref is None and None in (args.predictions, args.judge, args.priors, args.records):
        parser.error("--predictions, --judge, --priors and --records are required")

    from category_priors.evaluator import _all_ground_truth_instances, load_ply_xyz
    from category_priors.open_vocab_names import SMALL_TARGETS
    from category_priors.size_prior import TEACHER_SMALL_CLASSES, PriorTable, robust_extents
    from category_priors.taxonomy import load_taxonomy
    from tools.tail_ap import load

    classes = tuple(c.lower() for c in load_taxonomy().canonical_classes)
    if args.make_shape_ref is not None:
        return make_shape_ref(args, classes)
    small_classes = set(TEACHER_SMALL_CLASSES) | set(SMALL_TARGETS)
    scenes = json.loads(args.scenes.read_text(encoding="utf-8"))["scenes"]
    ground_truth, predicted, missing = load(args.gt, args.predictions, args.saga_root, scenes,
                                            0.05, args.min_mapped)
    tables = {}
    for mode, seed in MODES:
        for gate in ("range", "chi2"):
            try:
                tables[(mode, seed, gate)] = PriorTable(args.priors, classes, mode=mode, seed=seed,
                                                        gate=gate, tau=args.tau)
            except ValueError:
                pass                                   # chi2 not available for this file/mode
    pairing = {f"{m}{s}-{g}": getattr(t, "pairing", None) for (m, s, g), t in tables.items() if m == "shuffle"}
    ref = json.loads(args.shape_ref.read_text(encoding="utf-8")) if args.shape_ref else None
    gt_by_scene = {g.scene_id: g for g in ground_truth}
    by_scene: dict[str, list] = {}
    for p in predicted:
        by_scene.setdefault(p.scene_id, []).append(p)
    records = []
    for scene, preds in by_scene.items():
        output = json.loads((args.predictions / scene / "output.json").read_text(encoding="utf-8"))
        labels = np.asarray(output["point_labels"], dtype=np.int64)
        xyz = load_ply_xyz(args.saga_root / scene / PLY)
        gt = gt_by_scene[scene]
        drop = []
        for p in preds:
            name = classes[p.class_id]
            judged = (name in small_classes) if args.judge == "small-classes" else (p.score < args.score_cut)
            if not judged:
                continue
            best = 0.0
            for mask in _all_ground_truth_instances(gt, p.class_id):
                if mask.sum() < args.min_region_size:
                    continue
                inter = np.count_nonzero(mask & p.mask)
                if inter:
                    best = max(best, inter / np.count_nonzero(mask | p.mask))
            members = xyz[labels == p.instance_id]
            ext = robust_extents(members) if len(members) else np.zeros(3)
            row = {"scene": scene, "id": p.instance_id, "class": name, "score": p.score,
                   "n": int(len(members)), "iou": round(best, 4), "true": best >= 0.5,
                   "true25": best >= 0.25, "extents": [round(float(e), 4) for e in ext]}
            for (mode, seed, gate), table in tables.items():
                w, dist = table.weight(name, ext)
                row[f"{mode}{seed}-{gate}"] = None if dist is None else float(dist)
            comp, var = shape_numbers(members) if len(members) else (float("nan"), float("nan"))
            row["compact"], row["variation"] = comp, var
            if ref is not None:
                for key, value in (("compact", comp), ("variation", var)):
                    for scope in ("class", "pooled"):
                        entry = ref[key]["pooled"] if scope == "pooled" else ref[key]["class"].get(name)
                        row[f"{key}-{scope}"] = (None if entry is None or not np.isfinite(value)
                                                 else abs(value - entry[0]) / max(entry[1], 1e-6))
            records.append(row)
            if not row["true"]:
                drop.append(str(p.instance_id))
        if args.oracle_out is not None:
            out = dict(output)
            if args.oracle_keep == "true":
                out["instances"] = {k: v for k, v in output["instances"].items() if k not in drop}
            (args.oracle_out / scene).mkdir(parents=True, exist_ok=True)
            (args.oracle_out / scene / "output.json").write_text(json.dumps(out), encoding="utf-8")
    true = np.array([r["true"] for r in records], bool)
    summary = {"judged": len(records), "true_iou50": int(true.sum()),
               "true_iou25": int(sum(r["true25"] for r in records)), "missing": missing,
               "pairing": pairing, "auc": {}}
    keys = ["score"] + [f"{m}{s}-{g}" for (m, s, g) in tables] + \
           [f"{k}-{s}" for k in ("compact", "variation") for s in ("class", "pooled")]
    for key in keys:
        vals = np.array([np.nan if r.get(key) is None else (-r[key] if key == "score" else r[key])
                         for r in records], float)
        summary["auc"][key] = auc(vals[true], vals[~true])
    args.records.parent.mkdir(parents=True, exist_ok=True)
    args.records.write_text(json.dumps({"summary": summary, "records": records}, ensure_ascii=False),
                            encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

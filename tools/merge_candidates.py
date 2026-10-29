"""Merge fragments of the same object before any instance is declared.

The class-conditioned branch multiplied candidates by six: 62 per scene against
the baseline's nine, with 29 chairs in one room. Almost all of that is one object
cut into pieces, and the earlier project record already names the failure -- an
expanded candidate pool took AP50 from 18.33% to 6.39% while prediction count went
29 to 251, with "大量碎片、重复和误检". So the first step is not a threshold but a
merge:

* only candidates of the **same class** may merge -- class identity is discrete
  knowledge, not a size prior;
* they merge when their Gaussians touch on a **fixed** 2 cm voxel grid, or when
  their centroids are closer than half the mean extent.

Nothing class-specific is hard-coded here on purpose: the metric priors the
project already refuted ("a pen should have N Gaussians") are not used.

    python tools/merge_candidates.py --pools outputs/pools-a2 \
        --predictions outputs/tail-A2 --saga-root ... --output outputs/merged-a2
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from category_priors.prediction_contract import normalize_prediction  # noqa: E402

VOXEL = 0.02
CENTROID_FACTOR = 0.5


class UnionFind:
    def __init__(self, size: int):
        self.parent = list(range(size))

    def find(self, value: int) -> int:
        while self.parent[value] != value:
            self.parent[value] = self.parent[self.parent[value]]
            value = self.parent[value]
        return value

    def union(self, left: int, right: int) -> None:
        a, b = self.find(left), self.find(right)
        if a != b:
            self.parent[b] = a


def voxels(points: np.ndarray, size: float) -> set[tuple[int, int, int]]:
    if not len(points):
        return set()
    cells = np.floor(points / size).astype(np.int64)
    return {tuple(cell) for cell in cells}


def touching(left: set, right: set) -> bool:
    for cell in left:
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    if (cell[0] + dx, cell[1] + dy, cell[2] + dz) in right:
                        return True
    return False


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pools", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--saga-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scenes", type=Path, required=True)
    parser.add_argument("--no-merge", action="store_true", help="copy through without merging")
    parser.add_argument("--globals-fixed", action="store_true", help="never merge or rewrite the baseline's own instances; only consolidate branch fragments and add non-duplicates")
    parser.add_argument("--overlap-drop", type=float, default=0.5)
    args = parser.parse_args()

    from category_priors.evaluator import load_ply_xyz  # noqa: E402

    scenes = json.loads(args.scenes.read_text(encoding="utf-8"))["scenes"]
    args.output.mkdir(parents=True, exist_ok=True)
    summary = []
    for scene in scenes:
        pool_path = args.pools / f"{scene}.npz"
        source = args.predictions / scene / "output.json"
        if not pool_path.is_file() or not source.is_file():
            continue
        pool = np.load(pool_path, allow_pickle=True)
        labels = np.asarray(pool["labels"], dtype=np.int64)
        ids = np.asarray(pool["ids"], dtype=np.int64)
        classes = [str(value) for value in pool["klass"]]
        scores = np.asarray(pool["score"], dtype=np.float64)
        corners = np.asarray(pool["bbox"], dtype=np.float64).reshape(len(ids), -1)

        members = {int(instance_id): np.flatnonzero(labels == int(instance_id)) for instance_id in ids}
        origins = [str(value) for value in pool["origin"]]
        xyz = None
        if not args.no_merge:
            xyz = load_ply_xyz(args.saga_root / scene /
                               "output_models/point_cloud/iteration_30000/scene_point_cloud.ply")

        uf = UnionFind(len(ids))
        if xyz is not None:
            centroids = np.array([xyz[members[int(i)]].mean(0) if len(members[int(i)]) else np.zeros(3)
                                  for i in ids])
            extents = np.linalg.norm(corners.reshape(len(ids), 8, 3).max(1) - corners.reshape(len(ids), 8, 3).min(1),
                                     axis=1)
            cells = [voxels(xyz[members[int(i)]], VOXEL) for i in ids]
            for left in range(len(ids)):
                if not len(members[int(ids[left])]):
                    continue
                for right in range(left + 1, len(ids)):
                    if classes[left] != classes[right]:
                        continue
                    if args.globals_fixed and (origins[left] != "branch" or origins[right] != "branch"):
                        # The baseline's own instances are never rewritten; only the
                        # branch's fragments are consolidated among themselves.
                        continue
                    if not len(members[int(ids[right])]):
                        continue
                    close = np.linalg.norm(centroids[left] - centroids[right]) < CENTROID_FACTOR * 0.5 * (
                        extents[left] + extents[right])
                    if close or touching(cells[left], cells[right]):
                        uf.union(left, right)

        groups: dict[int, list[int]] = {}
        for index in range(len(ids)):
            groups.setdefault(uf.find(index), []).append(index)

        new_labels = np.full_like(labels, -1)
        instances = {}
        next_id = 0
        dropped_existing = 0
        global_members = [members[int(ids[i])] for i in range(len(ids)) if origins[i] != "branch"]
        for group in sorted(groups.values(), key=lambda g: -max(len(members[int(ids[i])]) for i in g)):
            union_members = np.concatenate([members[int(ids[i])] for i in group if len(members[int(ids[i])])]) \
                if any(len(members[int(ids[i])]) for i in group) else np.zeros(0, np.int64)
            if not len(union_members):
                continue
            if args.globals_fixed and all(origins[i] == "branch" for i in group):
                # Only add a branch group when it is not a re-discovery of an
                # existing instance; comparing member sets keeps that decision in
                # 3-D instead of in the image plane.
                duplicate = False
                for existing in global_members:
                    if len(np.intersect1d(union_members, existing)) / max(
                            len(np.union1d(union_members, existing)), 1) > args.overlap_drop:
                        duplicate = True
                        break
                if duplicate:
                    dropped_existing += 1
                    continue
            new_labels[union_members] = next_id
            best = max(group, key=lambda i: scores[i])
            instances[str(next_id)] = {"bbox": corners[best].tolist(),
                                       "class": classes[best],
                                       "score": float(scores[best])}
            next_id += 1

        payload = json.loads(source.read_text(encoding="utf-8"))
        payload["point_labels"] = new_labels.tolist()
        payload["instances"] = instances
        destination = args.output / scene
        destination.mkdir(parents=True, exist_ok=True)
        (destination / "output.json").write_text(
            json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        summary.append({"scene": scene, "before": int(len(ids)), "after": int(next_id),
                        "dropped_duplicate": dropped_existing})
        print(f"{scene}: {len(ids)} -> {next_id} (dup {dropped_existing})", flush=True)

    (args.output / "merge-summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    before = sum(row["before"] for row in summary)
    after = sum(row["after"] for row in summary)
    print(json.dumps({"scenes": len(summary), "before": before, "after": after,
                      "median_after": float(np.median([row["after"] for row in summary]))
                      if summary else 0.0}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

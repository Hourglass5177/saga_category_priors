"""Persist the class-naming comparison so the number in the write-up has an artifact.

The measurement that matters for the project's central question -- does the category-size
prior earn anything? -- compares two class sources on *identical* predictions:

    semantic  (``--class-mode semantic``)          -- what the feature field says
    fused     (``--class-mode fused``)             -- geometry prior + semantics + frequency

Every matched instance (IoU >= 0.25) is compared against its GT class, so the same instance
appears in both columns and the difference is only the class source.

    python tools/eval_class_naming.py --semantic ../outputs/amgfeat_a0 \
        --fused ../outputs/amgfeat_fused --scenes ../scratch/scenes20.json \
        --gt ../outputs/gt --saga-root <scannet-saga> --output ../outputs/prior_class_eval.json
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

ALIAS = {"socket": "power outlet", "switch": "light switch", "phone": "telephone"}
DEFAULT_ROOT = Path(
    "/mnt/data/3dgs-research/project/cloud-root/autodl-tmp/saga/data/scannet-saga"
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--semantic", type=Path, required=True)
    parser.add_argument("--fused", type=Path, required=True)
    parser.add_argument("--scenes", type=Path, required=True)
    parser.add_argument("--gt", type=Path, required=True)
    parser.add_argument("--saga-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--iou", type=float, default=0.25)
    parser.add_argument("--min-support", type=int, default=1500)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    from scipy.spatial import cKDTree

    from category_priors.evaluator import load_ground_truth_npz, load_ply_xyz
    from category_priors.taxonomy import load_taxonomy, normalize_label
    from tools.target_eval import _vertex_instance_classes

    names = load_taxonomy().canonical_classes
    scenes = json.loads(args.scenes.read_text(encoding="utf-8"))["scenes"]
    rows = []
    for scene in scenes:
        root = args.saga_root / scene
        gt_path = args.gt / f"{scene}.npz"
        ply = root / "output_models/point_cloud/iteration_30000/scene_point_cloud.ply"
        if not (gt_path.is_file() and ply.is_file()):
            continue
        xyz = load_ply_xyz(ply)
        coords, ground = load_ground_truth_npz(gt_path, scene)
        distance, nearest = cKDTree(coords).query(xyz, k=1, distance_upper_bound=0.05, workers=-1)
        mapped = np.isfinite(distance)
        truth = np.full(len(xyz), -1, dtype=np.int64)
        truth[mapped] = ground.instance[np.where(mapped, nearest, 0)[mapped]]
        gt_classes = _vertex_instance_classes(ground.semantic, ground.instance, names)

        payload = {}
        for tag, folder in (("semantic", args.semantic), ("fused", args.fused)):
            path = folder / scene / "output.json"
            if not path.is_file():
                payload = {}
                break
            payload[tag] = json.loads(path.read_text())
        if not payload:
            continue
        semantic_pred = np.asarray(payload["semantic"]["point_labels"], dtype=np.int64)
        pids, psizes = np.unique(semantic_pred[semantic_pred >= 0], return_counts=True)
        gids, gsizes = np.unique(truth[truth > 0], return_counts=True)
        valid = (truth > 0) & (semantic_pred >= 0)
        gp = np.searchsorted(gids, truth[valid])
        pp = np.searchsorted(pids, semantic_pred[valid])
        counts = np.bincount(gp * len(pids) + pp,
                             minlength=len(gids) * len(pids)).reshape(len(gids), len(pids)).astype(float)
        iou = counts / (gsizes[:, None] + psizes[None, :] - counts + 1e-9)

        for row, instance_id in enumerate(gids.tolist()):
            size = int(gsizes[row])
            if size < args.min_support:
                continue
            best = int(np.argmax(iou[row]))
            if iou[row, best] < args.iou:
                continue
            truth_name = gt_classes.get(int(instance_id))
            if truth_name is None:
                continue
            got = {}
            for tag in ("semantic", "fused"):
                instances = payload[tag]["instances"]
                got[tag] = normalize_label(instances.get(str(int(pids[best])), {}).get("class", ""))
            def correct(name: str) -> bool:
                return name == truth_name or ALIAS.get(name) == truth_name
            rows.append({"scene": scene, "instance": int(instance_id), "support": size,
                         "iou": round(float(iou[row, best]), 3), "gt_class": truth_name,
                         "semantic_class": got["semantic"], "fused_class": got["fused"],
                         "correct_semantic": bool(correct(got["semantic"])),
                         "correct_fused": bool(correct(got["fused"]))})

    per_class: dict[str, dict] = defaultdict(lambda: {"n": 0, "semantic": 0, "fused": 0,
                                                      "confusions": Counter()})
    for row in rows:
        entry = per_class[row["gt_class"]]
        entry["n"] += 1
        entry["semantic"] += int(row["correct_semantic"])
        entry["fused"] += int(row["correct_fused"])
        if not row["correct_fused"]:
            entry["confusions"][row["fused_class"] or "?"] += 1
    summary = {name: {"n": value["n"], "correct_semantic": value["semantic"],
                      "correct_fused": value["fused"],
                      "confusions": dict(value["confusions"].most_common(3))}
               for name, value in sorted(per_class.items(), key=lambda item: -item[1]["n"])}
    payload_out = {
        "instances": len(rows),
        "correct_semantic": sum(int(row["correct_semantic"]) for row in rows),
        "correct_fused": sum(int(row["correct_fused"]) for row in rows),
        "per_class": summary,
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload_out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"instances": payload_out["instances"],
                      "semantic": payload_out["correct_semantic"],
                      "fused": payload_out["correct_fused"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

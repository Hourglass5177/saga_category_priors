#!/usr/bin/env python3
"""Reproduce the original source/a800 lab baseline, with an optional small-object
protection arm.

This does not edit the teacher source or the lab dataset.  It materializes
``git archive <source-ref>`` in a temporary directory and runs the historical
``postprocess.py`` there.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

LAB_CLASSES = [
    "chair", "table", "plant", "flower", "foliage", "tv", "painting",
    "sofa", "cabinet", "bed", "wall", "floor", "ceiling", "person",
    "socket", "remote", "key", "book", "lighting", "switch", "door",
    "window", "lamp", "speaker", "computer", "fan", "refrigerator",
    "robot", "cup", "vase", "phone", "trash can",
]

# source/a800's default selected list plus door/window.  This is the original
# lab command needed to get the canonical 31-instance output.
LAB_SELECTED = [
    "chair", "table", "plant", "flower", "foliage", "tv", "painting",
    "sofa", "cabinet", "bed", "socket", "book", "remote", "key",
    "door", "window", "lamp", "speaker", "computer", "fan", "refrigerator",
    "robot", "cup", "vase", "phone", "trash can",
]

LAB_OTHER = ["socket", "book", "remote", "key", "cup", "vase", "phone"]

SHIM = '''"""Minimal pytorch3d.ops.knn_points used only by the historical baseline."""
import torch
from collections import namedtuple
KNN = namedtuple("KNN", "dists idx")
def knn_points(p1, p2, K=1, return_nn=False, **kwargs):
    if p1.dim() == 2:
        p1 = p1.unsqueeze(0)
    if p2.dim() == 2:
        p2 = p2.unsqueeze(0)
    B, N, _ = p1.shape
    dists_all, idx_all = [], []
    for b in range(B):
        ds, ix = [], []
        for s in range(0, N, 2048):
            d = torch.cdist(p1[b, s:s + 2048], p2[b])
            vals, ind = torch.topk(d, K, dim=1, largest=False)
            ds.append(vals)
            ix.append(ind)
        dists_all.append(torch.cat(ds, 0))
        idx_all.append(torch.cat(ix, 0))
    return KNN(torch.stack(dists_all, 0), torch.stack(idx_all, 0))
'''


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _patch_parser(source: str) -> str:
    anchor = '    parser.add_argument("--k", type=int, default=256)\n'
    if source.count(anchor) != 1:
        raise RuntimeError("source parser anchor not unique")
    extra = (
        '    parser.add_argument("--protect", action="store_true")\n'
        '    parser.add_argument("--protect_min", type=int, default=5)\n'
        '    parser.add_argument("--protect_max", type=int, default=9)\n'
        '    parser.add_argument("--protect_summary", type=str, default="")\n'
    )
    return source.replace(anchor, anchor + extra, 1)


def _patch_merge(source: str) -> str:
    # Initialize before the optional branch so the restore block can refer to
    # these names even when no small-object cluster was formed.
    anchor0 = (
        '    if label_features is not None and class_to_idx is not None and len(args.other_classes) > 0:\n'
    )
    if source.count(anchor0) != 1:
        raise RuntimeError("source branch anchor not unique")
    source = source.replace(
        anchor0,
        '    protected_ids = set()\n'
        '    merged_partition = None\n' + anchor0,
        1,
    )
    anchor2 = (
        '            print(f"Total instances before filters: {len(torch.unique(point_labels))}")\n'
    )
    if source.count(anchor2) != 1:
        raise RuntimeError("source merged-count anchor not unique")
    extra2 = (
        '            protected_ids = {int(max_main_instance_id) + 1 + int(i) for i in other_instance_to_class}\n'
        '            merged_partition = point_labels.detach().cpu().clone()\n'
    )
    return source.replace(anchor2, anchor2 + extra2, 1)


def _patch_restore(source: str) -> str:
    anchor = (
        '    point_labels = filter_num(point_labels, min_num=10)\n'
        '    end_time = datetime.now()\n'
    )
    if source.count(anchor) != 1:
        raise RuntimeError("source filter anchor not unique")
    extra = (
        '    if args.protect and merged_partition is not None:\n'
        '        from category_priors.small_object_protection import protected_small_mask, protection_summary\n'
        '        mask = protected_small_mask(merged_partition, protected_ids, args.protect_min, args.protect_max)\n'
        '        point_labels = point_labels.cpu()\n'
        '        point_labels[mask] = merged_partition[mask]\n'
        '        if args.protect_summary:\n'
        '            stats = protection_summary(merged_partition, protected_ids, args.protect_min, args.protect_max)\n'
        '            with open(args.protect_summary, "w", encoding="utf-8") as f:\n'
        '                json.dump(stats, f, ensure_ascii=False, indent=2)\n'
    )
    return source.replace(anchor, anchor + extra, 1)


def _materialize_source(source_ref: str, work: Path) -> Path:
    archive = work / "source.zip"
    subprocess.run(
        ["git", "archive", "--format=zip", f"--prefix=source/",
         f"{source_ref}", "-o", str(archive)],
        cwd=REPO_ROOT, check=True,
    )
    with tempfile.TemporaryDirectory(prefix="source-unzip-") as td:
        subprocess.run(["unzip", "-q", str(archive), "-d", td], check=True)
        source_dir = Path(td) / "source"
        if not source_dir.is_dir():
            raise RuntimeError("git archive did not contain source/")
        shutil.copytree(source_dir, work / "source")
    return work / "source"


def _write_shim(source_dir: Path) -> None:
    pkg = source_dir / "pytorch3d"
    pkg.mkdir(exist_ok=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "ops.py").write_text(SHIM, encoding="utf-8")


def _apply_protect_patch(source_dir: Path) -> None:
    path = source_dir / "postprocess.py"
    source = path.read_text(encoding="utf-8")
    source = _patch_parser(source)
    source = _patch_merge(source)
    source = _patch_restore(source)
    path.write_text(source, encoding="utf-8")


def _run_job(args, source_dir: Path, output: Path, protect_summary: Path | None, log: Path) -> None:
    lab = args.lab_root
    cmd = [
        args.python, "postprocess.py",
        "--sh_degree", "0", "--feature_dim", "32",
        "--images_path", str(lab / "fastRecon/dense/sparse/0/images"),
        "--sparse_path", str(lab / "fastRecon/dense/sparse/0"),
        "--masks_path", str(lab / "saga/masks"),
        "--labels_path", str(lab / "saga/labels"),
        "--label_features_path", str(lab / "saga/labels/label_features.pt"),
        "--mask_scales_path", str(lab / "saga/mask_scales"),
        "--point_cloud", str(lab / "output_models/point_cloud/iteration_30000/point_cloud.ply"),
        "--contrastive_feature_point_cloud_path", str(lab / "saga/contrastive_feature_point_cloud.ply"),
        "--scale_gate_path", str(lab / "saga/scale_gate.pt"),
        "--json_path", str(output),
        "--progress_path", str(output.with_suffix(".progress.txt")),
        "--classes", *LAB_CLASSES,
        "--selected_classes", *LAB_SELECTED,
        "--other_classes", *LAB_OTHER,
    ]
    if protect_summary is not None:
        cmd += ["--protect", "--protect_min", str(args.protect_min),
                "--protect_max", str(args.protect_max), "--protect_summary", str(protect_summary)]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT) + os.pathsep + str(source_dir)
    with log.open("w", encoding="utf-8") as f:
        f.write("CWD " + str(source_dir) + "\n")
        f.write("CMD " + " ".join(cmd) + "\n")
        f.flush()
        proc = subprocess.run(cmd, cwd=source_dir, env=env, stdout=f, stderr=subprocess.STDOUT)
    if proc.returncode != 0:
        raise RuntimeError(f"postprocess failed rc={proc.returncode}; see {log}")
    if not output.is_file():
        raise RuntimeError(f"postprocess did not write {output}")


def _summary(output: Path, canonical: Path) -> dict:
    data = json.loads(output.read_text(encoding="utf-8"))
    labels = data.get("point_labels", [])
    instances = data.get("instances", {})
    classes = sorted({row.get("class") for row in instances.values()})
    payload = {
        "output": str(output),
        "sha256": _sha256(output),
        "point_count": len(labels),
        "instance_count": len(instances),
        "classes": classes,
        "class_count": len(classes),
    }
    if canonical.is_file():
        ref = json.loads(canonical.read_text(encoding="utf-8"))
        ref_labels = ref.get("point_labels", [])
        payload["canonical"] = str(canonical)
        payload["canonical_sha256"] = _sha256(canonical)
        payload["canonical_instance_count"] = len(ref.get("instances", {}))
        payload["canonical_classes"] = sorted({row.get("class") for row in ref.get("instances", {}).values()})
        if len(labels) == len(ref_labels):
            diff = sum(int(a != b) for a, b in zip(labels, ref_labels))
            payload["point_diff"] = diff
            payload["point_diff_fraction"] = diff / max(1, len(labels))
        else:
            payload["point_diff"] = None
            payload["point_diff_fraction"] = None
            payload["point_diff_error"] = "point count differs"
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", nargs="?", choices=("baseline", "protect"), default=None)
    parser.add_argument("--lab-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--source-ref", default="8c5e167")
    parser.add_argument("--python", default="/mnt/data/3dgs-research/project/work/scale/env-saga/bin/python")
    parser.add_argument("--canonical", type=Path, default=None)
    parser.add_argument("--protect", action="store_true")
    parser.add_argument("--protect-min", type=int, default=5)
    parser.add_argument("--protect-max", type=int, default=9)
    parser.add_argument("--keep-source", action="store_true")
    args = parser.parse_args()
    if args.mode == "protect":
        args.protect = True
    elif args.mode == "baseline":
        args.protect = False

    lab = args.lab_root.resolve()
    if not (lab / "saga/labels/label_features.pt").is_file():
        parser.error(f"not a lab root: {lab}")
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    canonical = args.canonical or (lab / "saga/output.json")
    commit = subprocess.run(
        ["git", "rev-parse", "--short", args.source_ref], cwd=REPO_ROOT,
        check=True, capture_output=True, text=True,
    ).stdout.strip()
    work = Path(tempfile.mkdtemp(prefix="lab-a800-"))
    try:
        source_dir = _materialize_source(commit, work)
        _write_shim(source_dir)
        if args.protect:
            _apply_protect_patch(source_dir)
        output = out / ("protect.json" if args.protect else "baseline.json")
        log = out / ("protect.log" if args.protect else "baseline.log")
        psum = (out / "protection.json") if args.protect else None
        _run_job(args, source_dir, output, psum, log)
        payload = _summary(output, canonical)
        payload.update({
            "mode": "protect" if args.protect else "baseline",
            "source_ref": commit,
            "lab_root": str(lab),
            "requested_classes": LAB_CLASSES,
            "selected_classes": LAB_SELECTED,
            "other_classes": LAB_OTHER,
            "protect_min": args.protect_min if args.protect else None,
            "protect_max": args.protect_max if args.protect else None,
        })
        (out / "summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0
    finally:
        if args.keep_source:
            print(f"source kept: {work}")
        else:
            shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())

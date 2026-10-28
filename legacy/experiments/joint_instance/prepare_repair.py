"""CPU-only preparation for the authorized paired training experiment."""
import json
import os
from pathlib import Path
import time
import torch
from category_priors.joint_instance.full_image import prepare_full_image_cache, FullImageCache
from category_priors.joint_instance.data import read_manifest, load_scene, load_targets
from category_priors.joint_instance.repaired_observations import infer_role_labels, unique_groups, views

ROOT = Path("/mnt/data/3dgs-research/outputs/joint-instance-backbone-repair-20261017")
SOURCE = Path("/saga-validation/joint-instance")


def status(stage, **kwargs):
    value = dict(stage=stage, pid=os.getpid(), updated_at=time.time(), **kwargs)
    (ROOT / "preparation-status.json").write_text(json.dumps(value, indent=2))
    print(json.dumps(value), flush=True)


def main():
    torch.set_num_threads(4)
    ROOT.mkdir(parents=True, exist_ok=True)
    original = read_manifest(SOURCE / "manifest.json")
    rows = [{key: row[key] for key in ("scene_id", "physical_scene_id", "input", "target")}
            for row in original["train"]]
    if {row["scene_id"] for row in rows} != {"scene0191_00", "scene0119_00"}:
        raise ValueError("The paired repair only permits the two existing official training scenes")
    manifest = {key: original[key] for key in ("protocol", "official_train_list", "label_ids")}
    manifest.update(train=rows, development=[], evaluation=[], scope="training_only_backbone_repair")
    target = ROOT / "manifest.json"
    if target.exists() and json.loads(target.read_text()) != manifest:
        raise ValueError("Refusing to replace a different experiment manifest")
    target.write_text(json.dumps(manifest, indent=2))
    counts = torch.zeros(5)
    reports = {}
    for row in rows:
        sid = row["scene_id"]
        cache_root = ROOT / "full-image" / sid
        status("full_image_statistics", scene_id=sid)
        if not (cache_root / "cache.json").exists():
            prepare_full_image_cache(row["input"], SOURCE / "evidence" / sid, cache_root)
        scene = load_scene(row["input"])
        sparse_coverage = float(scene.features[:, scene.metadata["dense_support_index"]].mean())
        scene = FullImageCache(cache_root).aggregate(scene, list(range(len(scene.metadata["views"]))))
        targets = load_targets(row["target"])
        labels = infer_role_labels(scene, targets)
        for view in views(scene):
            used = set()
            for group, indices, _ in unique_groups(scene, view):
                for ai, index in enumerate(indices):
                    if index not in used:
                        counts += labels[group.group_id][ai]
                        used.add(index)
        visible = scene.features[:, scene.metadata["dense_support_index"]] > 0
        missing = [i for i in range(1, len(targets.instance_classes)+1)
                   if not (visible & (targets.instance_ids == i)).any()]
        reports[sid] = dict(sparse_gaussian_coverage=sparse_coverage,
            full_gaussian_coverage=float(visible.float().mean()), no_evidence_instances=missing,
            instances=len(targets.instance_classes))
        # Training labels are kept outside the image cache and never used by inference.
        torch.save(labels, ROOT / (sid + "-training-role-labels.pt"))
        del scene, targets, labels
    (ROOT / "preparation.json").write_text(json.dumps(dict(role_counts=counts.tolist(), scenes=reports), indent=2))
    status("ready", role_counts=counts.tolist(), scenes=reports)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        status("failed", error=repr(error))
        raise

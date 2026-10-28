"""Prepare training labels, leaving evaluation annotations unopened until scoring."""
import json
from pathlib import Path

from category_priors.joint_instance.data import prepare_targets, taxonomy


def row(root: Path, scene_id: str):
    labels = root / "targets" / (scene_id + ".npz")
    return dict(scene_id=scene_id, physical_scene_id=scene_id.rsplit("_", 1)[0],
                input=str(root / "inputs-native" / (scene_id + ".npz")), target=str(labels),
                mesh_target=str(labels.with_name(scene_id + "-mesh.npz")),
                mesh_mapping=str(labels.with_name(scene_id + "-mapping.npy")),
                official_gt=str(labels.with_name(scene_id + "-official.txt")))


if __name__ == "__main__":
    root = Path("/saga-validation/joint-instance")
    dataset = Path("/root/autodl-tmp/saga/data/scannet-minimal")
    manifest = dict(protocol="scannet200", scope="two_training_scene_implementation_pilot",
        official_train_list="/root/autodl-tmp/saga/tools/scannet-official/scannetv2_train.txt",
        label_ids=taxonomy()["label_ids"],
        train=[row(root, sid) for sid in ("scene0191_00", "scene0119_00")],
        development=[], evaluation=[row(root, sid) for sid in ("scene0025_01", "scene0645_00")])
    for entry in manifest["train"]:
        prepared = prepare_targets(entry["input"], dataset / "scans", dataset / "scannetv2-labels.combined.tsv", entry["target"])
        entry.update(prepared)
    output = root / "manifest.json"
    if output.exists():
        raise FileExistsError(output)
    output.write_text(json.dumps(manifest, indent=2))
    print(json.dumps({"manifest": str(output), "training_instances": {r["scene_id"]: r["instances"] for r in manifest["train"]}}))

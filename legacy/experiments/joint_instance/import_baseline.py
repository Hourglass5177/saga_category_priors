"""Import the original DEV2 B0, without reading evaluation labels or repairs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from category_priors.joint_instance.data import physical_id, taxonomy
from category_priors.joint_instance.evaluation import FrozenPredictions, save_frozen_predictions


LEGACY_ROOT = "/root/autodl-tmp/saga"
PLAN_RELATIVE = Path("artifacts/dev2-object-scope-v2-20260909/multiview-repair-20260918/"
                     "object-explanation-semantic-v2-20260919/before/category/plan.json")
SCENES = ("scene0025_01", "scene0645_00")
# Only exact names or explicit synonyms. Ambiguous/unavailable old names stay
# unknown; geometry is retained. This table is independent of evaluation GT.
CLASS_NAMES = {
    "chair": "chair", "table": "table", "plant": "plant", "flower": None,
    "foliage": None, "tv": "tv", "painting": "picture", "sofa": "couch",
    "cabinet": "cabinet", "bed": "bed", "wall": "wall", "floor": "floor",
    "ceiling": "ceiling", "person": "person", "socket": "power outlet",
    "remote": None, "key": None, "book": "book", "lighting": "light",
    "switch": "light switch", "door": "door", "window": "window", "lamp": "lamp",
    "speaker": "speaker", "computer": None, "fan": "fan", "refrigerator": "refrigerator",
    "robot": None, "cup": "cup", "vase": None, "phone": "telephone", "trash can": "trash can",
}


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def resolve(root: Path, value: str | Path) -> Path:
    text = str(value).replace("\\", "/")
    if text == LEGACY_ROOT or text.startswith(LEGACY_ROOT + "/"):
        return root / text[len(LEGACY_ROOT):].lstrip("/")
    path = Path(text)
    return path if path.is_absolute() else root / path


def inputs(root: Path) -> tuple[dict, dict[str, dict]]:
    plan = read(root / PLAN_RELATIVE)
    if set(plan["bindings"]) != set(SCENES) or plan["denominator"] != 374:
        raise ValueError("Expected the original two-scene, 374-C0 DEV2 cohort")
    if set(plan["classes32"]) != set(CLASS_NAMES):
        raise ValueError("Legacy vocabulary differs from the explicit 32-to-200 mapping")
    specs = {sid: read(resolve(root, plan["bindings"][sid]["spec"]["path"])) for sid in SCENES}
    return plan, specs


def import_original_b0(root: Path, output: Path) -> dict:
    root, output = root.resolve(), output.resolve()
    if output.exists():
        raise FileExistsError(f"Choose a new baseline output directory: {output}")
    plan, specs = inputs(root)
    vocab = taxonomy()
    mapping = {old: vocab["class_names"].index(new) if new is not None else -1
               for old, new in CLASS_NAMES.items()}
    converted, scenes = {}, {}
    for sid, spec in specs.items():
        source = resolve(root, spec["b0_output"])
        raw = read(source)
        labels = np.asarray(raw["point_labels"], dtype=np.int64)
        declared = sorted(int(key) for key in raw["instances"] if int(key) >= 0)
        orphan = set(np.unique(labels[labels >= 0])) - set(declared)
        if orphan:
            raise ValueError(f"{sid}: undeclared B0 instance labels {sorted(orphan)}")
        ids = np.zeros(len(labels), dtype=np.int64)
        classes, scores, records = [], [], []
        for slot, old_id in enumerate(declared, 1):
            item = raw["instances"][str(old_id)]
            name = str(item["class"]).strip().lower()
            if name not in mapping:
                raise ValueError(f"Unexpected B0 class {name!r}; do not infer it from GT")
            ids[labels == old_id] = slot
            classes.append(mapping[name]); scores.append(float(item["score"]))
            records.append(dict(original_id=old_id, slot_id=slot, original_class=name,
                                scannet200_class=CLASS_NAMES[name], class_id=mapping[name],
                                gaussian_count=int((labels == old_id).sum())))
        converted[sid] = FrozenPredictions(torch.from_numpy(ids), torch.tensor(classes), torch.tensor(scores),
                                           sid, physical_id(sid))
        scenes[sid] = dict(original_b0=str(source), point_cloud=str(resolve(root, spec["point_cloud_path"])),
                           point_count=len(labels), slot_count=len(declared), slots=records)
    output.mkdir(parents=True)
    for sid, prediction in converted.items():
        save_frozen_predictions(prediction, output / f"{sid}.npz")
    report = dict(schema="original_dev2_b0_import", source_plan=str(root / PLAN_RELATIVE),
                  evaluation_annotations_read=False, repaired_scene_results_read=False,
                  old32_to_scannet200={old: dict(class_name=CLASS_NAMES[old], class_id=mapping[old]) for old in plan["classes32"]},
                  unknown_policy="retain_instance_mask_and_score_with_class_id_minus_one", scenes=scenes)
    (output / "import.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(LEGACY_ROOT))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = import_original_b0(args.root, args.output)
    print(json.dumps({sid: {key: value for key, value in row.items() if key != "slots"}
                      for sid, row in report["scenes"].items()}, indent=2))


if __name__ == "__main__":
    main()

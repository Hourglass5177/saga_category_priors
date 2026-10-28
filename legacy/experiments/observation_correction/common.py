"""Small shared paths and serialization for the observation comparison."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

HOST = Path("/home/hust/3dgs-research")
OUTPUT = Path("/mnt/data/3dgs-research/outputs/观察校正")
ARCHIVE = HOST / "cloud-root/autodl-tmp/saga"
TRAIN_SCENES = ("scene0191_00", "scene0119_00")
EVALUATION_SCENES = ("scene0378_01", "scene0100_00")
SCENES = TRAIN_SCENES + EVALUATION_SCENES
METHODS = ("可见性汇总", "通用校正", "类别校正")


def local_path(value):
    text = str(value)
    for old, new in (
        ("/root/autodl-tmp/saga", ARCHIVE),
        ("/saga-validation", HOST / "validation"),
        ("/saga-runtime", HOST / "runtime"),
    ):
        if text == old or text.startswith(old + "/"):
            return Path(str(new) + text[len(old):])
    return Path(value)


def relocate(value):
    if isinstance(value, dict):
        return {k: relocate(v) for k, v in value.items()}
    if isinstance(value, list):
        return [relocate(v) for v in value]
    if isinstance(value, str) and value.startswith(("/root/autodl-tmp/saga", "/saga-")):
        return str(local_path(value))
    return value


def read(path):
    return json.loads(local_path(path).read_text(encoding="utf-8"))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2),
                         encoding="utf-8")
    temporary.replace(path)


def old_plan():
    return relocate(read(ARCHIVE / "artifacts/dev2-object-scope-v2-20260909/effective-repair-01/plan.json"))


def mask_ids(mask):
    return np.flatnonzero(np.asarray(mask, bool)).astype(np.int64)


def frame_number(name):
    return int(Path(name).stem.rsplit("-", 1)[-1])


def scene_root(scene_id):
    if scene_id in TRAIN_SCENES:
        return HOST / "validation/joint-instance/train-scenes" / scene_id
    if scene_id in EVALUATION_SCENES:
        return ARCHIVE / "data/scannet-saga" / scene_id
    raise ValueError("Scene is outside this small comparison: " + scene_id)


def image_path(root, name):
    folder = Path(root) / "fastRecon/dense/sparse/0/images"
    exact = folder / name
    if exact.is_file():
        return exact
    matches = list(folder.glob(Path(name).stem + ".*"))
    if len(matches) != 1:
        raise FileNotFoundError(exact)
    return matches[0]


def snapshot_npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".partial.npz")
    np.savez_compressed(temporary, **arrays)
    temporary.replace(path)

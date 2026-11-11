"""Checks for class-scale-normalised re-clustering.

The mechanism is a claim about distances: once the spatial term is divided by the class's
own typical size, the same 15 cm separates two cups and fuses two blobs of a table-sized
class. The checks pin that on synthetic Gaussians -- identical geometry in both classes, so
only ``r_c`` can explain a difference -- then the two control arms (one shared radius, and
the same radii permuted onto the wrong classes), the radius derived from the priors, that a
class pool holding a single object is not lost, and that the written ``point_labels`` and
``instances`` agree.
"""
from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.class_scale_cluster import (main as cluster_main, prior_scales,  # noqa: E402
                                       radius_table, recluster)

COUNT = 150                    # Gaussians per compact object
GAP = 0.15                     # metres between the two objects of one class
FEATURE_NOISE = 0.1            # angular spread of one class's contrastive features
SCALES = {"cup": 0.1, "table": 1.5}   # r_c in metres: a cup, a table


def unit(rows: np.ndarray) -> np.ndarray:
    return rows / np.maximum(np.linalg.norm(rows, axis=1, keepdims=True), 1e-8)


def scene(count: int = COUNT) -> tuple[dict, np.ndarray, np.ndarray]:
    """Two classes with two compact objects each, the same 15 cm apart in both.

    The layout is deliberately identical across the classes: only ``r_c`` differs, so any
    difference in the instances that come out is the class scale at work.
    """
    rng = np.random.default_rng(0)
    features, xyz, labels, names = [], [], [], []
    for index, name in enumerate(sorted(SCALES)):
        direction = rng.normal(size=32)
        direction /= np.linalg.norm(direction)
        for step in range(2):
            features.append(unit(np.tile(direction, (count, 1))
                                 + rng.normal(0.0, FEATURE_NOISE, size=(count, 32))))
            centre = np.array([4.0 * index + step * GAP, 0.0, 0.0])
            xyz.append(centre + rng.normal(0.0, 0.01, size=(count, 3)))
            labels.append(np.full(count, 2 * index + step))
            names.append(name)
    payload = {"point_labels": np.concatenate(labels).tolist(),
               "instances": {str(position): {"class": name, "score": 0.9}
                             for position, name in enumerate(names)}}
    return payload, np.concatenate(xyz), np.concatenate(features)


def instance_sizes(payload: dict) -> dict[str, list[int]]:
    """Members per class, sorted -- the shape of a prediction without its ids."""
    drawn = np.asarray(payload["point_labels"])
    sizes: dict[str, list[int]] = {}
    for key, entry in payload["instances"].items():
        sizes.setdefault(entry["class"], []).append(int((drawn == int(key)).sum()))
    return {name: sorted(values) for name, values in sizes.items()}


def test_class_scale_keeps_the_small_class_apart():
    payload, xyz, features = scene()
    rebuilt, report = recluster(payload, xyz, features, SCALES)
    sizes = instance_sizes(rebuilt)
    assert report["cup"]["r"] == 0.1 and report["table"]["r"] == 1.5
    assert (report["cup"]["instances_in"], report["cup"]["instances_out"]) == (2, 2)
    # 15 cm is 1.5 cup radii but 0.1 table radii: under the table's own scale the two
    # objects are one blob, so the cup stays two instances and the table fuses into one
    assert len(sizes["cup"]) == 2, sizes
    assert all(size > COUNT // 2 for size in sizes["cup"]), sizes
    assert max(sizes["cup"]) < 2 * COUNT, sizes
    assert len(sizes["table"]) == 1 and sizes["table"][0] > COUNT, sizes


def test_class_with_one_object_keeps_it():
    """A class pool that is a single object is the root cluster: it must not vanish."""
    payload, xyz, features = scene()
    labels = np.asarray(payload["point_labels"])
    single = {"point_labels": np.where(labels == 0, 0, -1).tolist(),
              "instances": {"0": {"class": "cup", "score": 0.9}}}
    rebuilt, report = recluster(single, xyz, features, SCALES)
    assert (report["cup"]["instances_in"], report["cup"]["instances_out"]) == (1, 1)
    assert instance_sizes(rebuilt) == {"cup": [COUNT]}


def test_global_mode_uses_the_scene_median_for_every_class():
    table = radius_table(SCALES, ["cup", "table"], "global")
    assert table == {"cup": 0.8, "table": 0.8}, table      # median of 0.1 m and 1.5 m
    # a class the priors never measured has no scale of its own and uses that median too
    assert radius_table(SCALES, ["cup", "table", "unicorn"])["unicorn"] == 0.8

    payload, xyz, features = scene()
    rebuilt, report = recluster(payload, xyz, features, SCALES, scale_mode="global")
    assert {row["r"] for row in report.values()} == {0.8}
    # one 0.8 m rule cannot tell the two cups apart: the shared radius fuses both classes
    sizes = instance_sizes(rebuilt)
    assert all(len(values) == 1 and values[0] > COUNT for values in sizes.values()), sizes


def test_shuffle_mode_puts_every_radius_on_the_wrong_class():
    scales = {"cup": 0.1, "table": 1.5, "chair": 0.5}
    classes = ["cup", "table", "chair"]
    assert radius_table(scales, classes) == scales          # class mode is the identity
    shuffled = radius_table(scales, classes, "shuffle", seed=0)
    # default_rng(0).permutation(3) = [2, 0, 1] over the sorted names chair, cup, table
    assert shuffled == {"chair": 1.5, "cup": 0.5, "table": 0.1}, shuffled
    assert sorted(shuffled.values()) == sorted(scales.values())  # scales kept, pairing lost


def test_prior_scales_use_the_longest_axis_of_measured_rows():
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "priors.json"
        path.write_text(json.dumps({
            "class_names": ["cup", "telephone", "mystery"],
            "valid": [True, True, False],
            "log_dimensions_mean": [np.log([0.12, 0.09, 0.07]).tolist(),
                                    np.log([0.2, 0.05, 0.01]).tolist(),
                                    [0.0, 0.0, 0.0]],
        }), encoding="utf-8")
        scales = prior_scales(path)
        assert set(scales) == {"cup", "telephone"}, scales   # the invalid row is not a 1 m row
        assert abs(scales["cup"] - 0.12) < 1e-9, scales
        # the pipeline says phone, the priors say telephone
        mapped = radius_table(scales, ["cup", "phone"])
        assert set(mapped) == {"cup", "phone"}, mapped
        assert abs(mapped["cup"] - 0.12) < 1e-9 and abs(mapped["phone"] - 0.2) < 1e-9, mapped


def test_written_labels_match_instance_ids():
    from category_priors import evaluator
    from tools import class_scale_cluster

    payload, xyz, features = scene()
    scene_id = "scene0000_00"
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        (root / "predictions" / scene_id).mkdir(parents=True)
        (root / "predictions" / scene_id / "output.json").write_text(json.dumps(payload),
                                                                    encoding="utf-8")
        (root / "scenes.json").write_text(json.dumps({"scenes": [scene_id]}), encoding="utf-8")
        (root / "priors.json").write_text(json.dumps({
            "class_names": ["cup", "table", "wall"],
            "valid": [True, True, False],
            "log_dimensions_mean": [np.log([0.1, 0.08, 0.06]).tolist(),
                                    np.log([1.5, 0.9, 0.8]).tolist(), [0.0, 0.0, 0.0]],
        }), encoding="utf-8")

        load_ply_xyz = evaluator.load_ply_xyz
        read_ply_features = class_scale_cluster.read_ply_features
        evaluator.load_ply_xyz = lambda path: xyz
        class_scale_cluster.read_ply_features = lambda path, prefix: features
        buffer = io.StringIO()
        try:
            with contextlib.redirect_stdout(buffer):
                code = cluster_main(["--predictions", str(root / "predictions"),
                                     "--features", str(root / "{scene}" / "features.ply"),
                                     "--scenes", str(root / "scenes.json"),
                                     "--xyz-root", str(root),
                                     "--priors", str(root / "priors.json"),
                                     "--out", str(root / "out")])
        finally:
            evaluator.load_ply_xyz = load_ply_xyz
            class_scale_cluster.read_ply_features = read_ply_features
        assert code == 0

        summary = json.loads(buffer.getvalue().splitlines()[-1])
        assert set(summary) == {"scenes", "mode", "instances_in", "instances_out", "median_r"}
        assert summary["scenes"] == 1 and summary["mode"] == "class"
        assert (summary["instances_in"], summary["instances_out"]) == (4, 3)
        assert summary["median_r"] == round(float(np.median([0.1, 1.5])), 4)

        written = json.loads((root / "out" / scene_id / "output.json").read_text(
            encoding="utf-8"))
        drawn = np.asarray(written["point_labels"])
        ids = sorted(int(value) for value in np.unique(drawn[drawn >= 0]))
        assert sorted(int(key) for key in written["instances"]) == ids
        assert sum(int((drawn == value).sum()) for value in ids) == int((drawn >= 0).sum())
        assert sorted(entry["class"] for entry in written["instances"].values()) == [
            "cup", "cup", "table"]
        assert all(len(entry["bbox"]) == 24 and entry["score"] == 0.9
                   for entry in written["instances"].values())


def main() -> int:
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print(f"ok {test.__name__}")
    print(f"{len(tests)} checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

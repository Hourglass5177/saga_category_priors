"""Checks for the per-class clustering threshold.

SoftGroup accepts an instance when its support reaches ``npoint_thr * class_numpoint_mean``
per class; this tool derives the same class-specific floor from the scene's density and the
class's size prior. The checks pin the arithmetic down (a low floor keeps two compact
clusters, a high one keeps none), the pass-through of classes the priors never measured,
and that the written labels agree with ``instances``.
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

from category_priors.class_posterior import FusionPriors  # noqa: E402
from tools.class_cluster import main as cluster_main, recluster  # noqa: E402

DIMS = (1.0, 1.0, 1.0)   # one cubic metre, so the priors' median volume is exactly 1
COUNT = 200              # points per compact cluster
LOW_K = 0.125            # 400 Gaussians / m^3 * k = 50, doubled to 100
HIGH_K = 0.375           # 400 Gaussians / m^3 * k = 150, doubled to 300


def compact(count: int = COUNT) -> np.ndarray:
    """Two compact, well separated 32-d blobs, one along each of two axes."""
    rng = np.random.default_rng(0)
    blocks = []
    for axis in (0, 1):
        block = np.zeros((count, 32))
        block[:, axis] = 1.0
        blocks.append(block + rng.normal(0.0, 0.01, size=block.shape))
    return np.concatenate(blocks)


def unit_box(count: int) -> np.ndarray:
    """``count`` points whose bounding box is exactly one cubic metre."""
    axis = np.linspace(0.0, 1.0, count)
    return np.column_stack([axis, axis[::-1], np.roll(axis, count // 2)])


def priors(*classes: str) -> FusionPriors:
    """One prior per class, centred on unit dimensions."""
    return FusionPriors(names=list(classes), prior_columns=list(range(len(classes))),
                        semantic_columns=list(range(len(classes))),
                        mean=np.log(np.tile(DIMS, (len(classes), 1))),
                        covariance=np.tile(np.eye(3) * 0.01, (len(classes), 1, 1)),
                        frequency=np.zeros(len(classes)))


def prediction(labels, classes: list[str]) -> dict:
    """Instance ``index`` of ``classes`` owns label ``index``."""
    return {"point_labels": [int(value) for value in labels],
            "instances": {str(index): {"class": name} for index, name in enumerate(classes)}}


def two_clusters() -> tuple[np.ndarray, np.ndarray]:
    labels = np.r_[np.zeros(COUNT, np.int64), np.ones(COUNT, np.int64)]
    return compact(), labels


def test_low_threshold_keeps_both_compact_clusters():
    features, labels = two_clusters()
    payload, per_class = recluster(prediction(labels, ["chair", "chair"]), unit_box(2 * COUNT),
                                   features, priors("chair"), LOW_K, 4)
    assert per_class == {"chair": {"threshold": 100, "instances_in": 2, "instances_out": 2}}
    assert payload["instances"] == {"0": {"class": "chair"}, "1": {"class": "chair"}}
    drawn = np.asarray(payload["point_labels"])
    assert sorted(int(count) for count in np.bincount(drawn, minlength=2)) == [COUNT, COUNT]


def test_high_threshold_keeps_nothing():
    features, labels = two_clusters()
    payload, per_class = recluster(prediction(labels, ["chair", "chair"]), unit_box(2 * COUNT),
                                   features, priors("chair"), HIGH_K, 4)
    assert per_class == {"chair": {"threshold": 300, "instances_in": 2, "instances_out": 0}}
    assert payload["instances"] == {}
    assert set(payload["point_labels"]) == {-1}


def test_classes_outside_the_vocabulary_pass_through():
    features, labels = two_clusters()
    extra = np.random.default_rng(1).normal(0.0, 0.01, size=(30, 32))
    # 430 Gaussians share the same box: 0.125 * 430 = 53.75 rounds to 54, doubled to 108
    payload, per_class = recluster(
        prediction(np.r_[labels, np.full(30, 2)], ["chair", "chair", "unicorn"]),
        unit_box(2 * COUNT + 30), np.concatenate([features, extra]),
        priors("chair"), LOW_K, 4)
    assert per_class["chair"] == {"threshold": 108, "instances_in": 2, "instances_out": 2}
    assert per_class["unicorn"] == {"threshold": None, "instances_in": 1, "instances_out": 1}
    drawn = np.asarray(payload["point_labels"])
    unicorn = [key for key, entry in payload["instances"].items() if entry["class"] == "unicorn"]
    assert len(unicorn) == 1 and int((drawn == int(unicorn[0])).sum()) == 30


def test_written_labels_match_instance_ids():
    from category_priors import evaluator
    from tools import class_cluster

    features, labels = two_clusters()
    extra = np.random.default_rng(1).normal(0.0, 0.01, size=(30, 32))
    xyz = unit_box(2 * COUNT + 30)
    scene = "scene0000_00"
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        (root / "predictions" / scene).mkdir(parents=True)
        (root / "predictions" / scene / "output.json").write_text(json.dumps(
            prediction(np.r_[labels, np.full(30, 2)], ["chair", "chair", "unicorn"])),
            encoding="utf-8")
        (root / "scenes.json").write_text(json.dumps({"scenes": [scene]}), encoding="utf-8")
        (root / "priors.json").write_text(json.dumps({
            "class_names": ["chair"], "counts": [10], "valid": [True],
            "log_dimensions_mean": [list(np.log(DIMS))],
            "log_dimensions_cov": [(np.eye(3) * 0.01).tolist()],
        }), encoding="utf-8")

        load_ply_xyz, read_ply_features = evaluator.load_ply_xyz, class_cluster.read_ply_features
        evaluator.load_ply_xyz = lambda path: xyz
        class_cluster.read_ply_features = lambda path, prefix: np.concatenate([features, extra])
        buffer = io.StringIO()
        try:
            with contextlib.redirect_stdout(buffer):
                code = cluster_main(["--predictions", str(root / "predictions"),
                                     "--features", str(root / "{scene}" / "features.ply"),
                                     "--scenes", str(root / "scenes.json"),
                                     "--xyz-root", str(root),
                                     "--priors", str(root / "priors.json"),
                                     "--k", str(LOW_K),
                                     "--out", str(root / "out")])
        finally:
            evaluator.load_ply_xyz = load_ply_xyz
            class_cluster.read_ply_features = read_ply_features
        assert code == 0
        summary = json.loads(buffer.getvalue().splitlines()[-1])
        assert summary["instances_out"] == 3 and set(summary["per_class"]) == {"chair", "unicorn"}

        written = json.loads((root / "out" / scene / "output.json").read_text(encoding="utf-8"))
        drawn = np.asarray(written["point_labels"])
        ids = sorted(int(value) for value in np.unique(drawn[drawn >= 0]))
        assert sorted(int(key) for key in written["instances"]) == ids
        assert sorted(entry["class"] for entry in written["instances"].values()) == [
            "chair", "chair", "unicorn"]
        assert sum(int((drawn == value).sum()) for value in ids) == len(drawn)


def main() -> int:
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print(f"ok {test.__name__}")
    print(f"{len(tests)} checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

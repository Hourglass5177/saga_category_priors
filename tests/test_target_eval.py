"""Checks for the per-class target evaluator.

The three behaviours that would silently corrupt the target table are covered directly: a
GT instance can be hit, absorbed by a larger prediction, or genuinely missed; the small
boundary is strict (1499 is small, 1500 is not); and a void instance (all vertices carry
``semantic == -1``) keeps its ScanNet instance id but must never enter the target
denominator.  The tests use synthetic label arrays only, so they run without any dataset,
PLY file, or scipy.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.target_eval import SceneMasks, summarise  # noqa: E402

TARGETS = ("cup", "book", "phone")


def make_scene(gt_labels, gt_classes, pred_labels, name="scene"):
    return SceneMasks(
        name,
        np.asarray(gt_labels, dtype=np.int64),
        dict(gt_classes),
        np.asarray(pred_labels, dtype=np.int64),
    )


def test_hit_absorbed_and_missed_are_counted_once_each():
    """One clean hit, one 60%-covered instance that still misses IoU 0.25, one trivial miss."""
    size = 5100
    gt = np.full(size, -1, dtype=np.int64)
    gt[0:1000] = 1        # cup, 1000 Gaussians
    gt[1000:2000] = 2     # book, 1000 Gaussians
    gt[2000:3000] = 3     # phone, 1000 Gaussians

    pred = np.full(size, -1, dtype=np.int64)
    pred[0:1000] = 10                  # exact cup copy -> IoU 1.0
    pred[1000:1600] = 11               # 60% of the book ...
    pred[3000:5100] = 11               # ... plus 2100 background -> IoU 0.19, share 0.60
    pred[2000:2100] = 12               # 10% of the phone -> share 0.10

    report = summarise(
        [make_scene(gt, {1: "cup", 2: "book", 3: "phone"}, pred)],
        TARGETS,
        support=1500,
        iou=0.25,
        absorbed_fraction=0.5,
    )

    assert report["per_class"]["cup"]["hit"] == 1, report["per_class"]["cup"]
    assert report["per_class"]["cup"]["absorbed"] == 0
    assert report["per_class"]["cup"]["missed"] == 0

    assert report["per_class"]["book"]["hit"] == 0, report["per_class"]["book"]
    assert report["per_class"]["book"]["absorbed"] == 1
    assert report["per_class"]["book"]["missed"] == 0

    assert report["per_class"]["phone"]["hit"] == 0, report["per_class"]["phone"]
    assert report["per_class"]["phone"]["absorbed"] == 0
    assert report["per_class"]["phone"]["missed"] == 1

    for record in report["per_class"].values():
        assert record["hit"] + record["absorbed"] + record["missed"] == record["gt"]
    assert report["buckets"]["<1500"]["hit"] == 1
    assert report["buckets"]["<1500"]["absorbed"] == 1
    assert report["buckets"]["<1500"]["missed"] == 1
    assert report["overall"]["instances"] == 3
    assert report["overall"]["target_recall"] == round(1 / 3, 4)
    # predictions 11 and 12 stay below IoU 0.25, so only the cup copy is a precision hit
    assert report["overall"]["precision"] == round(1 / 3, 4), report["overall"]


def test_small_boundary_is_strict():
    """1499 Gaussians is small, 1500 belongs to the next bucket."""
    size = 2999
    gt = np.full(size, -1, dtype=np.int64)
    gt[0:1499] = 1        # cup, one Gaussian short of the boundary
    gt[1499:2999] = 2     # book, exactly 1500 Gaussians
    pred = np.full(size, -1, dtype=np.int64)

    report = summarise([make_scene(gt, {1: "cup", 2: "book"}, pred)], TARGETS)

    assert report["per_class"]["cup"]["gt"] == 1
    assert report["per_class"]["cup"]["small"] == 1
    assert report["per_class"]["book"]["gt"] == 1
    assert report["per_class"]["book"]["small"] == 0
    assert report["buckets"]["<1500"]["gt"] == 1
    assert report["buckets"]["1500-5000"]["gt"] == 1
    assert report["buckets"][">=5000"]["gt"] == 0
    assert report["overall"]["instances"] == 2
    assert report["overall"]["target_recall"] == 0.0


def test_void_instance_is_not_a_target_instance():
    """A semantic=-1 instance keeps an id but must not move any target denominator."""
    size = 400
    gt = np.full(size, -1, dtype=np.int64)
    gt[0:200] = 1         # cup
    gt[200:400] = 2       # void: all vertices semantic=-1, class None
    pred = np.full(size, -1, dtype=np.int64)
    pred[0:200] = 10
    pred[200:400] = 11

    scene = make_scene(gt, {1: "cup", 2: None}, pred)
    report = summarise([scene], TARGETS)

    assert report["per_class"]["cup"]["gt"] == 1, report["per_class"]["cup"]
    assert report["per_class"]["cup"]["hit"] == 1
    assert report["overall"]["instances"] == 1, report["overall"]
    assert report["overall"]["target_recall"] == 1.0
    assert report["buckets"]["<1500"]["gt"] == 1, report["buckets"]
    assert sum(record["gt"] for record in report["per_class"].values()) == 1


def test_only_evaluable_target_instances_reach_the_table():
    """A non-target class is not reported, and an unpredicted target class is all missed."""
    size = 700
    gt = np.full(size, -1, dtype=np.int64)
    gt[0:200] = 1         # chair, not a target
    gt[200:400] = 2       # cup, target
    gt[400:700] = 3       # void, target-looking id but no semantic class
    pred = np.full(size, -1, dtype=np.int64)
    pred[0:200] = 10      # hits the chair

    report = summarise([make_scene(gt, {1: "chair", 2: "cup", 3: None}, pred)], TARGETS)

    assert "chair" not in report["per_class"]
    assert report["per_class"]["cup"]["gt"] == 1
    assert report["per_class"]["cup"]["missed"] == 1
    assert report["overall"]["instances"] == 1
    # the chair prediction is still a guardrail hit: precision asks only for any GT instance
    assert report["overall"]["precision"] == 1.0


def main() -> int:
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print(f"ok {test.__name__}")
    print(f"{len(tests)} checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

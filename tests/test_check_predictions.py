"""Unit tests for the pre-evaluation prediction checker (pure payloads)."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.check_predictions import check_payload  # noqa: E402


def payload(labels, classes, naming=True):
    instances = {}
    for index, name in enumerate(classes):
        entry = {"class": name}
        if naming:
            entry["naming"] = "clip"
        instances[str(index)] = entry
    return {"point_labels": labels, "instances": instances}


def test_good_payload_passes():
    report = check_payload(payload([0, 0, 1, 1], ["cup", "book"]),
                           canonical={"cup", "book"}, require_naming=True)
    assert report["errors"] == []
    assert report["instances"] == 2


def test_label_without_instance_fails():
    report = check_payload(payload([0, 2], ["cup"]), canonical={"cup"})
    assert report["errors"]


def test_instance_without_points_fails():
    report = check_payload(payload([0, 0], ["cup", "book"]), canonical={"cup", "book"})
    assert report["errors"]


def test_missing_class_fails():
    report = check_payload(payload([0], [""]), canonical={"cup"})
    assert report["errors"]


def test_missing_naming_fails_only_when_required():
    data = payload([0], ["cup"], naming=False)
    assert check_payload(data, canonical={"cup"})["errors"] == []
    assert check_payload(data, canonical={"cup"}, require_naming=True)["errors"]


def test_unknown_class_is_warning_or_error_by_flag():
    data = payload([0], ["door"])
    warned = check_payload(data, canonical={"cup"})
    strict = check_payload(data, canonical={"cup"}, strict_classes=True)
    assert warned["warnings"] and not warned["errors"]
    assert strict["errors"]


def test_base_members_must_not_change():
    base = payload([0, 0, 1, 1], ["cup", "book"])
    arm = payload([0, 0, 0, 1], ["cup", "book"])
    report = check_payload(arm, canonical={"cup", "book"}, base=base)
    assert report["errors"]
    assert report["base_instances_changed"] == 2


def test_base_may_add_new_instances():
    # same number of Gaussians; the arm relabels two background points as a new instance
    base = payload([0, 0, 1, 1, -1, -1], ["cup", "book"])
    arm = payload([0, 0, 1, 1, 2, 2], ["cup", "book", "lamp"])
    report = check_payload(arm, canonical={"cup", "book", "lamp"}, base=base)
    assert report["errors"] == []
    assert report["base_instances_checked"] == 2


if __name__ == "__main__":
    for function in list(globals().values()):
        if callable(function) and getattr(function, "__name__", "").startswith("test_"):
            function()
    print("test_check_predictions: OK")

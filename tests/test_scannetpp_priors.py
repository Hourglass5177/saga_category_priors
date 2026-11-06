"""Checks for the ScanNet++ size prior builder.

The prior only needs to be right about three things: it must recover known dimensions
from clean annotations, refuse degenerate boxes, and ignore labels it has no mapping
for. Everything else (outlier trimming, shrinkage) is a convenience on top.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.scannetpp_priors import (RAW_TO_CANONICAL, build_priors,  # noqa: E402
                                    collect_samples, compare_with_v2)


def make_scene(root: Path, sid: str, groups):
    path = root / "data" / sid / "scans"
    path.mkdir(parents=True, exist_ok=True)
    (path / "segments_anno.json").write_text(json.dumps({"segGroups": groups}))


def group(label, dims):
    return {"id": 1, "objectId": 1, "label": label, "segments": [1],
            "obb": {"axesLengths": list(dims), "centroid": [0, 0, 0]}}


def test_collects_and_sorts_dimensions(tmp_path):
    make_scene(tmp_path, "s1", [group("cup", [0.07, 0.12, 0.10]),
                                group("trash can", [0.4, 0.3, 0.35])])
    samples, raw_counts, skipped, files = collect_samples(tmp_path, max_axis=20, min_axis=0.005)
    assert files == 1
    assert raw_counts["cup"] == 1
    # dims are stored descending regardless of the annotation order
    np.testing.assert_allclose(samples["cup"][0], [0.12, 0.10, 0.07])
    assert "trash can" in samples


def test_degenerate_and_oversized_boxes_are_dropped(tmp_path):
    make_scene(tmp_path, "s1", [group("switch", [0.09, 0.07, 0.001]),
                                group("book", [30.0, 0.2, 0.03]),
                                group("cup", [0.12, 0.10, 0.07])])
    samples, _, skipped, _ = collect_samples(tmp_path, max_axis=20, min_axis=0.005)
    assert list(samples) == ["cup"]
    assert skipped["degenerate_axis"] == 1
    assert skipped["outlier_axis"] == 1


def test_unknown_labels_are_ignored(tmp_path):
    make_scene(tmp_path, "s1", [group("mystery widget", [0.2, 0.2, 0.2])])
    samples, _, _, _ = collect_samples(tmp_path, max_axis=20, min_axis=0.005)
    assert samples == {}


def test_recovers_known_dimensions():
    rng = np.random.default_rng(0)
    truth = np.array([0.12, 0.10, 0.07])
    samples = {"cup": [np.sort(truth * np.exp(rng.normal(0, 0.02, 3)))[::-1]
                       for _ in range(200)]}
    priors = build_priors(samples, shrinkage=0.1, reliability_k=20.0, min_samples=10,
                          low=0.01, high=0.99, source={"dataset": "test"})
    recovered = np.exp(np.asarray(priors["log_dimensions_mean"][0]))
    assert np.allclose(recovered, truth, rtol=0.05), (recovered, truth)
    assert priors["valid"][0] is True
    assert priors["counts"][0] == 200


def test_small_class_is_marked_invalid():
    samples = {"socket": [np.array([0.08, 0.07, 0.01]) for _ in range(3)]}
    priors = build_priors(samples, shrinkage=0.1, reliability_k=20.0, min_samples=10,
                          low=0.01, high=0.99, source={})
    assert priors["valid"][0] is False
    assert priors["reliability"][0] < 0.2


def test_schema_is_consumer_compatible(tmp_path):
    rng = np.random.default_rng(1)
    samples = {"cup": [np.sort(np.array([0.12, 0.10, 0.07]) * np.exp(rng.normal(0, 0.02, 3)))[::-1]
                       for _ in range(50)]}
    priors = build_priors(samples, shrinkage=0.1, reliability_k=20.0, min_samples=10,
                          low=0.01, high=0.99, source={})
    target = tmp_path / "v3.json"
    target.write_text(json.dumps(priors), encoding="utf-8")
    from category_priors.class_posterior import load_fusion_priors
    loaded = load_fusion_priors(target)
    assert "cup" in loaded.candidates
    assert loaded.mean.shape[0] == len(priors["class_names"])


def test_mapping_only_uses_declared_labels():
    assert RAW_TO_CANONICAL["mug"] == "cup"
    assert RAW_TO_CANONICAL["trash bin"] == "trash can"
    assert "mystery widget" not in RAW_TO_CANONICAL


def test_comparison_reports_ratio(tmp_path):
    v3 = {"class_names": ["cup", "socket"],
          "log_dimensions_mean": [np.log([0.12, 0.10, 0.07]).tolist(),
                                  np.log([0.08, 0.07, 0.01]).tolist()],
          "counts": [286, 220]}
    v2 = {"class_names": ["cup", "socket"],
          "log_dimensions_mean": [np.log([0.20, 0.12, 0.06]).tolist(),
                                  np.log([0.20, 0.10, 0.03]).tolist()],
          "counts": [52, 6]}
    path = tmp_path / "v2.json"
    path.write_text(json.dumps(v2), encoding="utf-8")
    report = compare_with_v2(v3, path)
    rows = {row["class"]: row for row in report["comparison"]}
    assert rows["cup"]["diagonal_ratio_v2_over_v3"] > 1.0
    assert rows["socket"]["v2_samples"] == 6


def main() -> int:
    import tempfile

    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_")]
    for test in tests:
        if test.__code__.co_argcount == 1:
            with tempfile.TemporaryDirectory() as directory:
                test(Path(directory))
        else:
            test()
        print(f"ok {test.__name__}")
    print(f"{len(tests)} checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

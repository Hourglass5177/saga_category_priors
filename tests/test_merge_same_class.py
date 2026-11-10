"""Checks for the same-class fragment merge.

The merge is the treatment arm of the paper, so the checks pin down its two decisions:
which pairs are adjacent at all, and whether the union is a better instance under one
class hypothesis than the fragments were on their own. Synthetic geometry keeps this free
of PLY files and GPU: two halves of a whole-body rod in front of a size prior fitted either
to the whole body or to one half.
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
from tools.merge_same_class import (main as merge_main,  # noqa: E402
                                    merge_instances, size_loglik)

WHOLE_DIMS = (0.20, 0.04, 0.02)      # what the two fragments make together
HALF_DIMS = (0.10, 0.04, 0.02)       # and what each fragment is on its own


def slab(start: float, stop: float, density: int = 9) -> np.ndarray:
    """A thin block along +x, so PCA extents are exactly ``(stop - start, 0.04, 0.02)``."""
    axes = (np.linspace(start, stop, density), np.linspace(0.0, 0.04, 5),
            np.linspace(0.0, 0.02, 5))
    return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)


def size_prior(class_name: str, dims: tuple[float, ...]) -> FusionPriors:
    """One-class prior whose mean log extents are ``dims``."""
    return FusionPriors(names=[class_name], prior_columns=[0], semantic_columns=[0],
                        mean=np.log(np.asarray([dims], dtype=np.float64)),
                        covariance=np.eye(3).reshape(1, 3, 3) * 0.25,
                        frequency=np.zeros(1))


def scene(classes: list[str], gap: float = 0.0, extra: int = 0,
          density: tuple[int, int] = (9, 9)) -> tuple[dict, np.ndarray]:
    """Two blocks ``gap`` apart, plus ``extra`` background points labelled -1."""
    first, second = slab(0.0, 0.1, density[0]), slab(0.1 + gap, 0.2 + gap, density[1])
    xyz = np.concatenate([first, second, np.zeros((extra, 3))])
    labels = np.concatenate([np.zeros(len(first), np.int64), np.ones(len(second), np.int64),
                             np.full(extra, -1, np.int64)])
    instances = {str(position): {"class": name, "bbox": []}
                 for position, name in enumerate(classes)}
    return {"point_labels": labels.tolist(), "instances": instances}, xyz


def test_whole_body_scores_above_either_half():
    first, second = slab(0.0, 0.1), slab(0.1, 0.2)
    body = np.concatenate([first, second])
    prior = size_prior("chair", WHOLE_DIMS)
    assert size_loglik(body, "chair", prior) > size_loglik(first, "chair", prior)
    assert size_loglik(body, "chair", prior) > size_loglik(second, "chair", prior)
    # the halves are equal, so nothing here depends on which one is compared
    assert abs(size_loglik(first, "chair", prior) - size_loglik(second, "chair", prior)) < 1e-9


def test_same_class_fragments_merge_when_the_union_is_more_plausible():
    payload, xyz = scene(["chair", "chair"])
    merged, pairs = merge_instances(payload, xyz, size_prior("chair", WHOLE_DIMS), 0.05,
                                    require_same_class=True, margin=0.0)
    assert pairs == 1
    assert list(merged["instances"]) == ["0"]
    assert merged["instances"]["0"]["class"] == "chair"
    assert merged["instances"]["0"]["merged_from"] == [0, 1]
    assert set(merged["point_labels"]) == {0}


def test_different_classes_do_not_merge_with_the_same_class_flag():
    payload, xyz = scene(["chair", "table"])
    merged, pairs = merge_instances(payload, xyz, size_prior("chair", WHOLE_DIMS), 0.05,
                                    require_same_class=True, margin=0.0)
    assert pairs == 0
    assert list(merged["instances"]) == ["0", "1"]
    assert merged["instances"]["1"]["class"] == "table"


def test_merge_is_refused_when_the_union_is_the_worse_object():
    payload, xyz = scene(["chair", "chair"])
    # a prior fitted to one half: joining the halves makes the body too long for the class
    merged, pairs = merge_instances(payload, xyz, size_prior("chair", HALF_DIMS), 0.05,
                                    require_same_class=True, margin=0.0)
    assert pairs == 0
    assert list(merged["instances"]) == ["0", "1"]


def test_flag_off_merges_on_geometry_alone_and_keeps_the_larger_class():
    payload, xyz = scene(["chair", "table"], density=(11, 9))
    prior = size_prior("chair", WHOLE_DIMS)
    vetoed, vetoed_pairs = merge_instances(payload, xyz, prior, 0.05,
                                          require_same_class=True, margin=0.0)
    assert vetoed_pairs == 0 and list(vetoed["instances"]) == ["0", "1"]
    merged, pairs = merge_instances(payload, xyz, prior, 0.05,
                                   require_same_class=False, margin=0.0)
    assert pairs == 1
    assert merged["instances"]["0"]["class"] == "chair"    # the larger fragment's name


def test_fragments_further_apart_than_the_distance_do_not_merge():
    near, near_xyz = scene(["chair", "chair"])
    far, far_xyz = scene(["chair", "chair"], gap=0.15)
    prior = size_prior("chair", WHOLE_DIMS)
    assert merge_instances(near, near_xyz, prior, 0.05, True, 0.0)[1] == 1
    assert merge_instances(far, far_xyz, prior, 0.05, True, 0.0)[1] == 0
    # the gate itself would allow the far pair: only proximity keeps them apart
    assert merge_instances(far, far_xyz, prior, 0.2, True, 0.0)[1] == 1


def test_plausibility_margin_vetoes_a_merge_geometry_allows():
    payload, xyz = scene(["chair", "chair"])
    prior = size_prior("chair", WHOLE_DIMS)
    allowed = merge_instances(payload, xyz, prior, 0.05, True, 0.0)[1]
    blocked = merge_instances(payload, xyz, prior, 0.05, True, 2.0)[1]
    assert (allowed, blocked) == (1, 0)


def test_out_directory_gets_one_renumbered_prediction():
    from category_priors import evaluator

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        scene_id = "scene0000_00"
        payload, xyz = scene(["chair", "chair"], extra=3)
        source = root / "predictions" / scene_id
        source.mkdir(parents=True)
        (source / "output.json").write_text(json.dumps(payload), encoding="utf-8")
        (root / "scenes.json").write_text(json.dumps({"scenes": [scene_id]}), encoding="utf-8")
        (root / "priors.json").write_text(json.dumps({
            "class_names": ["chair"], "counts": [10], "valid": [True],
            "log_dimensions_mean": [list(np.log(WHOLE_DIMS))],
            "log_dimensions_cov": [(np.eye(3) * 0.25).tolist()],
        }), encoding="utf-8")

        load_ply_xyz = evaluator.load_ply_xyz
        evaluator.load_ply_xyz = lambda path: xyz
        buffer = io.StringIO()
        try:
            with contextlib.redirect_stdout(buffer):
                code = merge_main(["--predictions", str(root / "predictions"),
                                   "--scenes", str(root / "scenes.json"),
                                   "--xyz-root", str(root), "--priors", str(root / "priors.json"),
                                   "--require-same-class", "--out", str(root / "out")])
        finally:
            evaluator.load_ply_xyz = load_ply_xyz
        assert code == 0
        assert json.loads(buffer.getvalue().splitlines()[-1]) == {
            "scenes": 1, "merged_pairs": 1, "instances_before": 2, "instances_after": 1}

        written = json.loads((root / "out" / scene_id / "output.json")
                             .read_text(encoding="utf-8"))
        labels = np.asarray(written["point_labels"])
        assert list(written["instances"]) == ["0"]
        assert written["instances"]["0"]["merged_from"] == [0, 1]
        assert set(labels[labels >= 0]) == {0}
        assert int((labels < 0).sum()) == 3              # background is untouched


def main() -> int:
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print(f"ok {test.__name__}")
    print(f"{len(tests)} checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

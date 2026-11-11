"""Checks for noise rescue and its class-conditioned size rule.

The scientific point is that "some class's size fits" cannot tell a correctly paired class
from a permuted one: shuffling ``s_c`` across the class names leaves the union of windows
unchanged, so that rule cannot test whether the class evidence and the size agree. These
checks pin what the class arm adds, on one synthetic scene where the four rules must
disagree:

* ``none`` accepts a blob no class's window covers, so it is not ``union`` in disguise;
* a blob whose CLIP top-1 class is ``cup`` but whose size is table-sized passes ``union``
  (table's window) and fails ``class`` (the two kinds of evidence disagree);
* under ``shuffle`` the same blob passes exactly when the permutation hands ``cup`` the
  table's size -- it is the pairing, not the set of sizes, that the rule reads;
* blob ids are the centroid order and survive a different point order, so a pre-computed
  CLIP score file lines up across runs.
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

from tools.noise_rescue import (clip_distribution, main as rescue_main,  # noqa: E402
                                ordered_blobs, rescue_scene, shuffle_scales)

LINK = 0.5                     # the grid spacing is at most 0.14·L, so every blob connects
MIN_POINTS = 20
SUPPORT = 7 * 4 * 4            # Gaussians of every synthetic blob
SCALES = {"cup": 0.10, "table": 1.50}
SCENE = "scene0000_00"
# (longest axis, CLIP distribution), in centroid order along x: 0 m, 4 m, 8 m, 12 m
BLOBS = (
    (0.10, {"cup": 0.8, "table": 0.2}),     # cup-sized, pictures say cup
    (1.50, {"cup": 0.7, "table": 0.3}),     # table-sized, pictures say cup
    (0.045, {"cup": 0.9, "table": 0.1}),    # below every class's window
    (0.11, {"cup": 0.2, "table": 0.8}),     # cup-sized, pictures say table
)


def cloud(centre: tuple[float, float, float], longest: float, rng) -> np.ndarray:
    """A gridded ellipsoid whose PCA extents are ``longest`` by ``0.4·L`` by ``0.32·L``."""
    dims = (longest, 0.4 * longest, 0.32 * longest)
    axes = [np.linspace(-value / 2, value / 2, count)
            for value, count in zip(dims, (7, 4, 4))]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    return grid + np.asarray(centre, dtype=float) + rng.normal(0.0, longest * 0.005, grid.shape)


def scene() -> tuple[dict, np.ndarray, dict]:
    rng = np.random.default_rng(0)
    clouds = [cloud((4.0 * index, 0.0, 0.0), longest, rng)
              for index, (longest, _) in enumerate(BLOBS)]
    xyz = np.concatenate(clouds)
    payload = {"point_labels": np.full(len(xyz), -1).tolist(), "instances": {}}
    scores = {str(index): {"classes": ["cup", "table"],
                           "scores": [distribution["cup"], distribution["table"]]}
              for index, (_, distribution) in enumerate(BLOBS)}
    return payload, xyz, scores


def rescued(payload: dict, xyz: np.ndarray, scores: dict | None, mode: str,
            seed: int = 0) -> tuple[dict[int, str], dict]:
    """Rescue one copy of the scene; return ``{blob id: class}`` and the count report."""
    copy = json.loads(json.dumps(payload))
    written, report = rescue_scene(copy, xyz, SCALES, mode=mode, scores=scores,
                                   max_ratio=1.5, link=LINK, min_points=MIN_POINTS,
                                   seed=seed)
    rescued = {entry["rescue_blob"]: entry["class"]
               for entry in written["instances"].values()}
    return rescued, report


def test_none_ignores_size_and_differs_from_union():
    payload, xyz, scores = scene()
    union, union_report = rescued(payload, xyz, None, "union")
    nothing, none_report = rescued(payload, xyz, None, "none")
    # 4.5 cm is smaller than the smallest window (0.10 / 1.5), so only the size-free rule
    # can keep it; 10 cm, 1.5 m and 11 cm all fit some class's window
    assert sorted(union) == [0, 1, 3], union
    assert sorted(nothing) == [0, 1, 2, 3], nothing
    assert set(union) < set(nothing)
    assert union_report["rejected_rule"] == 1 and none_report["rejected_rule"] == 0
    # with no CLIP file there is no class evidence at all, so the size-free arm names nothing
    assert set(nothing.values()) == {"object"}


def test_class_rule_rejects_the_blob_whose_class_and_size_disagree():
    payload, xyz, scores = scene()
    union, _ = rescued(payload, xyz, scores, "union")
    classed, report = rescued(payload, xyz, scores, "class")
    assert union[1] == "table"          # only the size speaks, and it says table
    assert classed == {0: "cup"}, classed   # the pictures say cup, the size says table
    assert 1 not in classed and 1 in union
    assert report["rejected_rule"] == 3 and report["unscored"] == 0
    # the 11 cm blob is cup-sized but its top-1 class (table) is not: also rejected
    assert 3 not in classed


def test_shuffle_accepts_exactly_when_the_pairing_changes():
    payload, xyz, scores = scene()
    classed, _ = rescued(payload, xyz, scores, "class")
    # an identity permutation is the class rule again: same sizes, same pairs, same answer
    identity, _ = rescued(payload, xyz, scores, "shuffle", seed=0)
    assert identity == classed, identity
    assert shuffle_scales(SCALES, ["cup", "table"], 0) == SCALES
    # seed 3 swaps the two sizes: cup now carries 1.5 m, so the cup-looking table-sized
    # blob is accepted, and the cup-sized one loses its size
    swapped_table = shuffle_scales(SCALES, ["cup", "table"], 3)
    assert swapped_table == {"cup": 1.50, "table": 0.10}, swapped_table
    swapped, _ = rescued(payload, xyz, scores, "shuffle", seed=3)
    assert sorted(swapped) == [1, 3], swapped
    assert swapped[1] == "cup" and 1 not in classed
    assert 0 not in swapped and 0 in classed


def test_blob_ids_are_the_centroid_order_and_reproducible():
    payload, xyz, scores = scene()
    blobs = ordered_blobs(xyz, LINK, MIN_POINTS)
    assert len(blobs) == 4
    centres = [xyz[blob].mean(axis=0) for blob in blobs]
    assert all(centres[index][0] < centres[index + 1][0] for index in range(3)), centres
    # a different point order is a different component labelling, not a different numbering
    order = np.random.default_rng(1).permutation(len(xyz))
    again = ordered_blobs(xyz[order], LINK, MIN_POINTS)
    moved = [[round(float(value), 6) for value in xyz[order][piece].mean(axis=0)]
             for piece in again]
    first = [[round(float(value), 6) for value in centre] for centre in centres]
    assert moved == first, (moved, first)
    # and the score file still lands on the same blobs: the rescued pair does not move
    shuffled_payload = {"point_labels": np.full(len(xyz), -1).tolist(), "instances": {}}
    written, _ = rescue_scene(shuffled_payload, xyz[order], SCALES, mode="class",
                              scores=scores, max_ratio=1.5, link=LINK,
                              min_points=MIN_POINTS)
    assert {(entry["rescue_blob"], entry["class"])
            for entry in written["instances"].values()} == {(0, "cup")}


def test_clip_distribution_accepts_probabilities_and_cosines():
    names, q = clip_distribution({"classes": ["cup", "table"], "scores": [0.8, 0.2]})
    assert names == ["cup", "table"]
    assert abs(q.sum() - 1.0) < 1e-12 and abs(q[0] - 0.8) < 1e-12
    _, cosine = clip_distribution({"classes": ["cup", "table"], "scores": [0.26, 0.10]})
    assert abs(cosine.sum() - 1.0) < 1e-12 and abs(cosine[0] - 0.26 / 0.36) < 1e-12
    _, signed = clip_distribution({"classes": ["cup", "table"], "scores": [-0.1, 0.3]})
    assert abs(signed.sum() - 1.0) < 1e-12 and signed[1] > signed[0]


def write_scene(root: Path, payload: dict, scores: dict) -> None:
    (root / "predictions" / SCENE).mkdir(parents=True)
    (root / "predictions" / SCENE / "output.json").write_text(json.dumps(payload),
                                                              encoding="utf-8")
    (root / "scenes.json").write_text(json.dumps({"scenes": [SCENE]}), encoding="utf-8")
    (root / "priors.json").write_text(json.dumps({
        "class_names": ["cup", "table"], "valid": [True, True],
        "log_dimensions_mean": [np.log([0.10, 0.08, 0.06]).tolist(),
                                np.log([1.50, 0.90, 0.80]).tolist()],
    }), encoding="utf-8")
    (root / "clip_scores.json").write_text(json.dumps({SCENE: scores}), encoding="utf-8")


def run(root: Path, xyz: np.ndarray, mode: str,
        extra: list[str] | None = None) -> tuple[dict, dict, str]:
    """Run the tool on one scene; return the written payload, summary and stderr."""
    from tools import noise_rescue

    original = noise_rescue.load_ply_xyz
    noise_rescue.load_ply_xyz = lambda path: xyz
    out = root / "out" / mode
    buffer, errors = io.StringIO(), io.StringIO()
    try:
        with contextlib.redirect_stdout(buffer), contextlib.redirect_stderr(errors):
            code = rescue_main(["--predictions", str(root / "predictions"),
                                "--scenes", str(root / "scenes.json"),
                                "--xyz-root", str(root),
                                "--priors", str(root / "priors.json"),
                                "--link", str(LINK), "--min-points", str(MIN_POINTS),
                                "--max-ratio", "1.5", "--size-mode", mode,
                                "--out", str(out)] + (extra or []))
    finally:
        noise_rescue.load_ply_xyz = original
    assert code == 0
    written = json.loads((out / SCENE / "output.json").read_text(encoding="utf-8"))
    summary = json.loads(buffer.getvalue().splitlines()[-1])
    return written, summary, errors.getvalue()


def test_cli_writes_the_blob_ids_and_the_four_acceptance_counts():
    payload, xyz, scores = scene()
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        write_scene(root, payload, scores)
        written, summary, _ = run(root, xyz, "none")
        assert summary["size_mode"] == "none"
        assert sorted(entry["rescue_blob"]
                      for entry in written["instances"].values()) == [0, 1, 2, 3]
        assert all(entry["support"] == SUPPORT for entry in written["instances"].values())
        assert all(entry["class"] == "object" for entry in written["instances"].values())

        written, summary, _ = run(root, xyz, "union")
        assert sorted(entry["rescue_blob"]
                      for entry in written["instances"].values()) == [0, 1, 3]
        assert summary["rescued"] == 3

        written, summary, _ = run(root, xyz, "class",
                                  ["--clip-scores", str(root / "clip_scores.json")])
        assert [entry["rescue_blob"] for entry in written["instances"].values()] == [0]
        assert written["instances"]["0"]["class"] == "cup"
        assert written["noise_rescue"]["size_mode"] == "class"
        assert summary["rescued"] == 1

        written, summary, _ = run(root, xyz, "shuffle",
                                  ["--clip-scores", str(root / "clip_scores.json"),
                                   "--seed", "3"])
        assert sorted(entry["rescue_blob"]
                      for entry in written["instances"].values()) == [1, 3]
        assert summary["rescued"] == 2
        # the original instances are untouched and every rescued blob is labelled
        drawn = np.asarray(written["point_labels"])
        assert int((drawn < 0).sum()) == len(xyz) - 2 * SUPPORT


def test_class_without_clip_scores_falls_back_to_union():
    payload, xyz, scores = scene()
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        write_scene(root, payload, scores)
        written, summary, errors = run(root, xyz, "class")
        assert "without --clip-scores" in errors
        assert summary["size_mode"] == "union" and summary["rescued"] == 3
        assert sorted(entry["rescue_blob"]
                      for entry in written["instances"].values()) == [0, 1, 3]

        # a file that exists but does not cover this scene keeps the class rule and finds
        # no evidence at all: not a silent fallback to the size-only rule
        elsewhere = root / "elsewhere.json"
        elsewhere.write_text(json.dumps({"another_scene": scores}), encoding="utf-8")
        written, summary, errors = run(root, xyz, "class", ["--clip-scores", str(elsewhere)])
        assert "no CLIP scores" in errors
        assert summary["size_mode"] == "class" and summary["rescued"] == 0
        assert not written["instances"]


def test_score_ids_beyond_this_enumeration_are_reported():
    payload, xyz, scores = scene()
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        write_scene(root, payload, scores)
        stale = dict(scores)
        stale["4"] = {"classes": ["cup", "table"], "scores": [0.9, 0.1]}
        stale_path = root / "stale.json"
        stale_path.write_text(json.dumps({SCENE: stale}), encoding="utf-8")
        _, summary, errors = run(root, xyz, "class", ["--clip-scores", str(stale_path)])
        # the known ids still line up; the one past the blob count is called out, because
        # a file built with other --link/--min-points would silently name the wrong blobs
        assert "same --link and --min-points" in errors
        assert summary["rescued"] == 1


def main() -> int:
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print(f"ok {test.__name__}")
    print(f"{len(tests)} checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

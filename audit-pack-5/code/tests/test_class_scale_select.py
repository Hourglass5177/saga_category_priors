"""Checks for choosing the tiling scale per class.

The tool makes two decisions, and the checks pin both down: when the two scales describe the
same Gaussians, the reading whose *own* class's principal extents are more plausible keeps
them, and a fine win takes the whole contested region instead of carving its own members out
of it. Synthetic geometry keeps this free of PLY files and GPU: a cup-sized body and a
table-sized one in front of a prior fitted to exactly those two classes.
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
from tools.class_scale_select import main as select_main, select  # noqa: E402

CUP_DIMS = (0.10, 0.08, 0.06)      # what the fine tiling gets right
TABLE_DIMS = (1.50, 1.00, 0.80)    # and what the coarse tiling gets right
EXTENTS = {"cup": CUP_DIMS, "table": TABLE_DIMS}


def box(dims: tuple[float, ...], density: int = 5,
        origin: tuple[float, ...] = (0.0, 0.0, 0.0)) -> np.ndarray:
    """A filled block whose PCA extents are exactly ``dims``."""
    axes = (np.linspace(0.0, length, density) for length in dims)
    return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3) + origin


def size_priors(*classes: str) -> FusionPriors:
    """One tight prior per named class, centred on that class's extents."""
    names = list(classes)
    return FusionPriors(names=names, prior_columns=list(range(len(names))),
                        semantic_columns=list(range(len(names))),
                        mean=np.log(np.asarray([EXTENTS[name] for name in names])),
                        covariance=np.tile(np.eye(3) * 0.01, (len(names), 1, 1)),
                        frequency=np.zeros(len(names)))


def prediction(labels, classes: list[str]) -> dict:
    """One scene's prediction; instance ``index`` of ``classes`` owns label ``index``."""
    return {"point_labels": [int(value) for value in labels],
            "instances": {str(index): {"class": name} for index, name in enumerate(classes)}}


def test_disjoint_scales_both_survive():
    fine_body, coarse_body = box(CUP_DIMS), box(TABLE_DIMS, origin=(3.0, 0.0, 0.0))
    xyz = np.concatenate([fine_body, coarse_body])
    size = len(fine_body)
    fine = prediction(np.r_[np.zeros(size, np.int64), np.full(size, -1)], ["cup"])
    coarse = prediction(np.r_[np.full(size, -1), np.zeros(size, np.int64)], ["table"])
    payload, fine_kept, coarse_kept = select(fine, coarse, xyz, size_priors("cup", "table"), 0.5)
    labels = np.asarray(payload["point_labels"])
    # nothing overlaps, so no arbitration happens: each scale keeps its own object
    assert (fine_kept, coarse_kept) == (1, 0)
    assert payload["instances"] == {"0": {"class": "table"}, "1": {"class": "cup"}}
    assert set(labels[:size]) == {1} and set(labels[size:]) == {0}


def test_fine_reading_wins_the_whole_region():
    body = box(CUP_DIMS)
    edge = np.asarray([[0.2, 0.2, 0.2]])          # coarse-only point: its region is wider
    xyz = np.concatenate([body, edge])
    fine = prediction(np.r_[np.zeros(len(body), np.int64), np.full(len(edge), -1)], ["cup"])
    coarse = prediction(np.zeros(len(xyz), np.int64), ["table"])
    payload, fine_kept, coarse_kept = select(fine, coarse, xyz, size_priors("cup", "table"), 0.5)
    labels = np.asarray(payload["point_labels"])
    assert (fine_kept, coarse_kept) == (1, 0)
    assert payload["instances"] == {"0": {"class": "cup"}}   # the coarse name is gone
    assert set(labels) == {0}                                # and its edge point came along


def test_coarse_reading_wins_when_the_fragment_fits_its_class_worse():
    body = box(TABLE_DIMS)
    block = np.arange(len(body)).reshape(5, 5, 5)[:3, :3, :3].ravel()   # a corner of the body
    fine_labels = np.full(len(body), -1, np.int64)
    fine_labels[block] = 0
    fine = prediction(fine_labels, ["cup"])      # a table-sized object called a cup
    coarse = prediction(np.zeros(len(body), np.int64), ["table"])
    payload, fine_kept, coarse_kept = select(fine, coarse, body, size_priors("cup", "table"), 0.5)
    assert (fine_kept, coarse_kept) == (0, 1)
    assert payload["instances"] == {"0": {"class": "table"}}
    assert set(payload["point_labels"]) == {0}


def test_written_instances_match_the_labels():
    from category_priors import evaluator

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        scene_id = "scene0000_00"
        cup_body = box(CUP_DIMS)                            # fine wins: coarse is wrong here
        edge = np.asarray([[0.2, 0.2, 0.2]])                # a coarse-only point of that region
        table = box(TABLE_DIMS, origin=(3.0, 0.0, 0.0))      # kept by the coarse scale
        extra = box(CUP_DIMS, density=3, origin=(6.0, 0.0, 0.0))   # fine-only object
        xyz = np.concatenate([cup_body, edge, table, extra])
        block = 126 + np.arange(len(table)).reshape(5, 5, 5)[:3, :3, :3].ravel()

        fine_labels = np.full(len(xyz), -1, np.int64)
        fine_labels[:125] = 0
        fine_labels[251:] = 1
        fine_labels[block] = 2
        coarse_labels = np.full(len(xyz), -1, np.int64)
        coarse_labels[:126] = 0
        coarse_labels[126:251] = 1
        for name, payload in (("fine", prediction(fine_labels, ["cup"] * 3)),
                              ("coarse", prediction(coarse_labels, ["table"] * 2))):
            (root / name / scene_id).mkdir(parents=True)
            (root / name / scene_id / "output.json").write_text(json.dumps(payload),
                                                                encoding="utf-8")
        (root / "scenes.json").write_text(json.dumps({"scenes": [scene_id]}), encoding="utf-8")
        (root / "priors.json").write_text(json.dumps({
            "class_names": ["cup", "table"], "counts": [10, 10], "valid": [True, True],
            "log_dimensions_mean": [list(np.log(CUP_DIMS)), list(np.log(TABLE_DIMS))],
            "log_dimensions_cov": [(np.eye(3) * 0.01).tolist()] * 2,
        }), encoding="utf-8")

        load_ply_xyz = evaluator.load_ply_xyz
        evaluator.load_ply_xyz = lambda path: xyz
        buffer = io.StringIO()
        try:
            with contextlib.redirect_stdout(buffer):
                code = select_main(["--fine", str(root / "fine"),
                                    "--coarse", str(root / "coarse"),
                                    "--scenes", str(root / "scenes.json"),
                                    "--xyz-root", str(root),
                                    "--priors", str(root / "priors.json"),
                                    "--out", str(root / "out")])
        finally:
            evaluator.load_ply_xyz = load_ply_xyz
        assert code == 0
        assert json.loads(buffer.getvalue().splitlines()[-1]) == {
            "scenes": 1, "fine_kept": 2, "coarse_kept": 1}

        written = json.loads((root / "out" / scene_id / "output.json").read_text(encoding="utf-8"))
        labels = np.asarray(written["point_labels"])
        ids = np.unique(labels[labels >= 0])
        assert list(written["instances"]) == [str(value) for value in ids]
        assert written["class_scale_select"] == {"overlap": 0.5, "fine_kept": 2,
                                                 "coarse_kept": 1}
        assert int((labels < 0).sum()) == 0
        # the fine win merged 125 cup points with the coarse region's edge point, the coarse
        # scale kept its whole table, and the fine-only object stayed separate
        assert sorted(int((labels == value).sum()) for value in ids) == [27, 125, 126]
        assert sorted(entry["class"] for entry in written["instances"].values()) == [
            "cup", "cup", "table"]


def main() -> int:
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print(f"ok {test.__name__}")
    print(f"{len(tests)} checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

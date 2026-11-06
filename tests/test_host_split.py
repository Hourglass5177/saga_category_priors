"""End-to-end checks of the host-split recovery on synthetic scenes.

The mechanism under test is "k-means proposes, the class size prior accepts": every
scene here plants known feature groups inside one baseline host, so a block that
comes out wrong is traceable to the size gate, the connectivity test or the
rollback guard rather than to a noisy real scene.  No scene, baseline or candidate
file is read.
"""
from __future__ import annotations

import json
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from category_priors.class_posterior import load_fusion_priors  # noqa: E402
from tools.host_split import SplitConfig, part_class, run, target_table  # noqa: E402

# log metres, copied from configs/baseline/metric-priors-train-v2.json so the test
# priors keep the real class geometry while staying a self-contained fixture
TARGET_MEANS = {
    "cup": [-1.749, -2.048, -2.316],
    "power outlet": [-1.707, -2.029, -3.323],
    "telephone": [-1.176, -1.599, -2.395],
    "speaker": [-0.682, -1.148, -1.385],
    "light switch": [-1.815, -2.191, -4.031],
    "book": [-0.409, -1.130, -1.822],
    "lamp": [-0.649, -1.126, -1.474],
    "trash can": [-0.582, -0.858, -1.161],
}
PRIOR_VARIANCE = 0.05


def write_priors(directory: Path) -> Path:
    """A stand-in for the v2 priors file holding the eight alias classes."""
    names = list(TARGET_MEANS)
    payload = {
        "schema": "saga-metric-priors-train",
        "class_names": names,
        "counts": [100] * len(names),
        "valid": [True] * len(names),
        "log_dimensions_mean": [TARGET_MEANS[name] for name in names],
        "log_dimensions_cov": [(np.eye(3) * PRIOR_VARIANCE).tolist() for _ in names],
    }
    path = directory / "priors.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


@contextmanager
def priors_fixture():
    with tempfile.TemporaryDirectory() as directory:
        yield load_fusion_priors(write_priors(Path(directory)))


def grid_box(size, spacing: float, origin=(0.0, 0.0, 0.0)) -> np.ndarray:
    """A filled rectangular grid, so its PCA extents equal ``size`` exactly.

    The spacing stays below the 2 cm connectivity voxel; a grid at exactly the
    voxel size can drop a cell and look disconnected.
    """
    axes = [np.arange(0.0, length + spacing / 2, spacing) for length in size]
    mesh = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    return mesh + np.asarray(origin, dtype=np.float64)


def one_hot(index: int, dims: int = 8) -> np.ndarray:
    vector = np.zeros(dims, dtype=np.float64)
    vector[index] = 1.0
    return vector


def assemble(groups) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Stack ``(points, feature_index)`` groups into one host."""
    points = np.vstack([group for group, _ in groups])
    features = np.vstack([np.tile(one_hot(index), (len(group), 1)) for group, index in groups])
    return points, features, np.zeros(len(points), dtype=np.int64)


def host_scene(with_tiny: bool = False):
    """A two-body 1.8 m host with either a cup-sized or an undersized embedded block.

    Each body is a class-free 1.8 m slab, so the size gate must reject it; the
    embedded block is dense and carries its own feature, so k-means can isolate it.
    """
    lower = grid_box((1.8, 0.24, 0.12), spacing=0.015)                  # flat body
    upper = grid_box((1.8, 0.24, 0.12), spacing=0.015, origin=(0.0, 0.0, 0.12))
    groups = [(lower, 0), (upper, 1)]
    offset = len(lower) + len(upper)
    if with_tiny:
        block = grid_box((0.05, 0.05, 0.05), spacing=0.0125, origin=(0.8, 0.05, 0.05))
    else:
        # 0.174 m longest extent == exp(cup.mean[0]), so the block is an exact cup and
        # no other class sits closer to a ratio of one. The old fixture used 0.24 m,
        # which only looked like a cup while the rule compared against the cube
        # diagonal; against the typical longest edge it is 1.38x a cup and 0.78x a
        # telephone.
        block = grid_box((0.174, 0.14, 0.09), spacing=0.015, origin=(0.7, 0.02, 0.0))
    groups.append((block, 2))
    points, features, labels = assemble(groups)
    members = np.arange(offset, offset + len(block))
    return points, features, labels, members


def neck_host():
    """One host that is two big bodies joined only by a thin neck.

    The neck is compact and class-sized, so it gets proposed; carving it leaves the
    two bodies disconnected, which is exactly what the rollback guard exists for.
    """
    left = grid_box((1.8, 0.2, 0.15), spacing=0.015)
    neck = grid_box((0.44, 0.06, 0.06), spacing=0.015, origin=(1.78, 0.07, 0.045))
    right = grid_box((1.8, 0.2, 0.15), spacing=0.015, origin=(2.2, 0.0, 0.0))
    groups = [(left, 0), (neck, 1), (right, 0)]
    points, features, labels = assemble(groups)
    members = np.arange(len(left), len(left) + len(neck))
    return points, features, labels, members


def baseline_instance(name: str = "sofa") -> dict:
    return {"bbox": [0.0] * 24, "class": name, "score": 0.9}


def test_target_table_covers_the_eight_classes():
    with priors_fixture() as priors:
        table = target_table(priors)
    assert [row.name for row in table] == ["cup", "socket", "phone", "speaker", "switch",
                                           "book", "lamp", "trash can"]
    assert np.isclose(dict((row.name, row.diagonal) for row in table)["cup"], 0.238, atol=0.005)


def test_size_window_accepts_a_cup_block_and_rejects_odd_sizes():
    with priors_fixture() as priors:
        table = target_table(priors)
    window = (0.5, 2.0)
    # the window is against the class's typical longest edge, exp(mean[0]) = 0.174 m
    cup = part_class(0.174, table, window)
    assert cup is not None and cup[0].name == "cup", cup
    assert np.isclose(cup[1], 0.174 / 0.174, atol=0.01)
    assert part_class(0.05, table, window) is None      # below every window
    assert part_class(1.90, table, window) is None      # the 1.8 m host body


def test_cup_sized_block_is_cut_out_and_named():
    """k-means separates the embedded block; the size prior gives it a small class.

    The exact name is not asserted: a 0.174 m block is within 4% of a power outlet's
    typical longest edge (0.181 m) and within 7% of a light switch's (0.163 m), so
    which of the three small classes wins is a fixture detail rather than the property
    under test -- what matters is that the block is isolated and that the prior keeps
    it among the small classes instead of calling it furniture.
    """
    points, features, labels, block = host_scene()
    with priors_fixture() as priors:
        result = run(points, features, labels, {0: baseline_instance()}, priors,
                     SplitConfig(ks=(2, 3)))

    assert result.stats["hosts_considered"] == 1
    assert result.stats["hosts_split"] == 1
    assert result.stats["parts_accepted"] == 1, result.stats
    part = result.parts[0]
    assert np.isin(block, part.members).mean() > 0.9, "the embedded cup block was not recovered"
    assert part.class_name in {"cup", "socket", "switch"}, (part.class_name, part.size_ratio)
    assert result.stats["parts_by_class"] == {part.class_name: 1}
    assert (result.labels[block] == 1).all()
    assert result.instances["1"]["class"] == part.class_name
    assert 0.0 < result.instances["1"]["score"] <= 1.0
    # the host keeps its id and the rest of its Gaussians
    assert (result.labels == 0).sum() > 0
    assert result.instances["0"]["class"] == "sofa"
    assert result.instances["0"]["bbox"] != [0.0] * 24


def test_block_outside_every_size_window_is_rejected():
    """A 5 cm block is nothing the eight classes describe, so nothing is carved."""
    points, features, labels, _ = host_scene(with_tiny=True)
    with priors_fixture() as priors:
        result = run(points, features, labels, {0: baseline_instance()}, priors,
                     SplitConfig(ks=(3,)))

    assert result.stats["hosts_considered"] == 1
    assert result.stats["hosts_split"] == 0
    assert result.stats["parts_accepted"] == 0
    assert result.stats["parts_by_class"] == {}
    assert (result.labels == 0).all()
    assert result.instances == {"0": baseline_instance()}


def test_split_is_rolled_back_when_the_host_would_break_apart():
    """The neck is class-sized, but removing it cuts the host in two."""
    points, features, labels, neck = neck_host()
    with priors_fixture() as priors:
        result = run(points, features, labels, {0: baseline_instance()}, priors,
                     SplitConfig(ks=(2,), local_radius=5.0))

    assert result.stats["hosts_considered"] == 1
    assert result.stats["hosts_split"] == 0
    assert result.stats["parts_accepted"] == 0
    assert (result.labels == 0).all()
    assert result.instances == {"0": baseline_instance()}
    assert (result.labels[neck] == 0).all()


def test_small_instances_are_not_hosts():
    """A 0.4 m instance is already object-sized, so it is not considered at all."""
    points = grid_box((0.4, 0.2, 0.15), spacing=0.02)
    features = np.tile(one_hot(0), (len(points), 1))
    labels = np.zeros(len(points), dtype=np.int64)
    with priors_fixture() as priors:
        result = run(points, features, labels, {0: baseline_instance("table")}, priors,
                     SplitConfig())
    assert result.stats["hosts_considered"] == 0
    assert (result.labels == 0).all()


def main() -> int:
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print(f"ok {test.__name__}")
    print(f"{len(tests)} checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

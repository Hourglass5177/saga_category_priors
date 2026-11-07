"""Checks for the seed proposer and its bundle writer.

The proposer is the front half of the recovery chain, so the properties that matter are:
agreement merges lifts that describe the same thing *and only when different frames propose
them*, the consensus core is what most members agree on, and the emitted bundles are
readable by the exact code that consumes them downstream (``grow_from_masks.py``).
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.seed_bundles import write_bundles  # noqa: E402
from tools.seed_proposer import (agreement_groups, guess_class,  # noqa: E402
                                 pca_extents, prior_diagonals)


def test_same_region_from_different_frames_merges():
    first = np.arange(100)
    second = np.arange(90, 190)          # 10 shared of 190 union -> below threshold
    third = np.arange(0, 100)            # identical to the first, but another frame
    groups = agreement_groups([first, second, third], ["frame-a", "frame-b", "frame-c"], 0.5)
    assert len(groups) == 2, groups
    sizes = sorted(len(group) for group in groups)
    assert sizes == [1, 2], sizes


def test_same_frame_never_confirms_itself():
    """A duplicate mask on one view is a duplicate, not evidence."""
    first = np.arange(100)
    duplicate = np.arange(100)
    groups = agreement_groups([first, duplicate], ["frame-a", "frame-a"], 0.5)
    assert len(groups) == 2, groups


def test_jaccard_threshold_decides():
    first = np.arange(100)
    half = np.arange(50, 150)            # 50 shared, 150 union = 0.33
    loose = agreement_groups([first, half], ["a", "b"], 0.3)
    strict = agreement_groups([first, half], ["a", "b"], 0.5)
    assert len(loose) == 1 and len(strict) == 2


def test_pca_extents_are_sorted_and_metric():
    box = np.stack(np.meshgrid(np.linspace(0, 0.4, 8), np.linspace(0, 0.2, 6),
                               np.linspace(0, 0.1, 4)), axis=-1).reshape(-1, 3)
    extents = pca_extents(box)
    assert extents[0] >= extents[1] >= extents[2]
    assert abs(extents[0] - 0.4) < 1e-6, extents


def test_prior_diagonals_skip_unmeasured_classes():
    import numpy as np

    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "priors.json"
        path.write_text(json.dumps({
            "class_names": ["cup", "wall"],
            "valid": [True, False],
            "log_dimensions_mean": [np.log([0.09, 0.08, 0.06]).tolist(), [0.0, 0.0, 0.0]],
        }), encoding="utf-8")
        table = prior_diagonals(path)
        assert "cup" in table and "wall" not in table
        assert abs(table["cup"] - float(np.linalg.norm([0.09, 0.08, 0.06]))) < 1e-6


def test_class_guess_stays_inside_the_target_set():
    from category_priors.class_posterior import load_fusion_priors

    priors_path = ROOT / "configs/baseline/metric-priors-train-v2.json"
    priors = load_fusion_priors(priors_path)
    diagonals = prior_diagonals(priors_path)
    name, second, gap = guess_class(np.array([0.10, 0.08, 0.06]), priors, diagonals)
    assert name in {"cup", "socket", "phone", "speaker", "switch", "book", "lamp", "trash can",
                    "object"}, name
    assert gap >= 0.0
    assert isinstance(second, str)


def test_bundles_are_readable_by_the_growth_tool():
    import torch

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        masks_dir = root / "masks" / "scene0001_00"
        masks_dir.mkdir(parents=True)
        stack = torch.zeros(3, 16, 16, dtype=torch.bool)
        stack[0, 2:6, 2:6] = True
        stack[1, 3:7, 3:7] = True
        torch.save(stack, masks_dir / "frame-000010.pt")
        seeds = {"targets": [{"id": 7, "scene": "scene0001_00",
                              "mask_refs": [{"frame": "frame-000010", "mask": 0},
                                            {"frame": "frame-000010", "mask": 1}]}]}
        seeds_path = root / "seeds.json"
        seeds_path.write_text(json.dumps(seeds), encoding="utf-8")
        written = write_bundles(seeds_path, root / "masks", root / "bundles")
        assert written == 1
        payload = np.load(root / "bundles" / "scene0001_00__7.npz", allow_pickle=True)
        # the reader in grow_from_masks.py does exactly this
        frames = [str(name) for name in payload["frames"]]
        masks = payload["masks"]
        assert frames == ["frame-000010", "frame-000010"]
        assert masks.shape == (2, 16, 16)
        assert masks[0, 3, 3] and masks[1, 5, 5]


def test_bundle_writer_skips_missing_masks():
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        seeds = {"targets": [{"id": 1, "scene": "scene0002_00",
                              "mask_refs": [{"frame": "frame-000000", "mask": 4}]}]}
        seeds_path = root / "seeds.json"
        seeds_path.write_text(json.dumps(seeds), encoding="utf-8")
        assert write_bundles(seeds_path, root / "absent", root / "bundles") == 0


def main() -> int:
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print(f"ok {test.__name__}")
    print(f"{len(tests)} checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

import numpy as np
import torch

from category_priors.focus_densify import (focus_summary, load_focus_masks, pad_threshold,
                                           per_gaussian_threshold, project_in_mask,
                                           save_focus_masks)


def test_off_returns_the_scalar_threshold():
    hits = torch.tensor([0.0, 3.0, 1.0])
    denom = torch.ones(3, 1)
    assert per_gaussian_threshold(0.0002, hits, denom, "off", 0.25) == 0.0002
    assert per_gaussian_threshold(0.0002, None, denom, "mask", 0.25) == 0.0002
    # scalar threshold is untouched by padding, and the original comparisons hold
    assert pad_threshold(0.0002, 10, 0.0002) == 0.0002
    assert focus_summary(0.0002, 0.0002) == 0


def test_mask_mode_lowers_only_focus_gaussians():
    hits = torch.tensor([0.0, 3.0, 1.0, 0.0])
    threshold = per_gaussian_threshold(1.0, hits, torch.ones(4, 1), "mask", 0.25)
    assert threshold.tolist() == [1.0, 0.25, 0.25, 1.0]
    grads = torch.tensor([[0.5], [0.5], [0.1], [1.0]])
    selected = torch.norm(grads, dim=-1) >= threshold
    assert selected.tolist() == [False, True, False, True]
    assert focus_summary(threshold, 1.0) == 2
    padded = pad_threshold(threshold, 6, 1.0)
    assert padded.tolist() == [1.0, 0.25, 0.25, 1.0, 1.0, 1.0]


def test_random_mode_matches_the_budget_among_observed():
    hits = torch.zeros(100)
    hits[:10] = 1
    denom = torch.zeros(100, 1)
    denom[50:] = 1
    threshold = per_gaussian_threshold(1.0, hits, denom, "random", 0.25,
                                       torch.Generator().manual_seed(0))
    focus = threshold < 1.0
    assert int(focus.sum()) == 10
    assert not bool(focus[:50].any())  # only observed Gaussians are drawn


def test_projection_into_mask_rescales_to_mask_resolution():
    # identity view, simple perspective: x_ndc = x / z, y_ndc = y / z, w = z
    proj = torch.zeros(4, 4)
    proj[0, 0] = 1.0
    proj[1, 1] = 1.0
    proj[2, 3] = 1.0
    xyz = torch.tensor([[0.0, 0.0, 2.0],     # image centre
                        [0.9, 0.9, 1.0],     # bottom-right corner area
                        [0.0, 0.0, -1.0]])   # behind the camera
    mask = torch.zeros(4, 8, dtype=torch.bool)  # half of a 16 x 8 image
    mask[2, 4] = True                            # centre pixel at mask resolution
    mask[3, 7] = True
    inside = project_in_mask(xyz, proj, 16, 8, mask)
    assert inside.tolist() == [True, True, False]


def test_focus_mask_roundtrip(tmp_path):
    rng = np.random.default_rng(0)
    masks = {"frame_000000": rng.random((7, 9)) > 0.5, "frame_000010": np.zeros((7, 9), bool)}
    save_focus_masks(tmp_path / "s.npz", masks)
    loaded = load_focus_masks(tmp_path / "s.npz")
    assert set(loaded) == set(masks)
    for key in masks:
        assert np.array_equal(loaded[key].numpy(), masks[key])

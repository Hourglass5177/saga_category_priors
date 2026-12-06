"""Pixel round-trip for step-1 mask storage and the class token spans of --label_mode span.

grounded_SAM_masks.py imports SAM / GroundingDINO / supervision at module level; they are
stubbed here because only the pure helpers are under test.
"""
import sys
import types

import numpy as np
import pytest

torch = pytest.importorskip("torch")


def _import_module():
    for name in ("segment_anything", "supervision", "groundingdino", "groundingdino.util",
                 "groundingdino.util.inference"):
        sys.modules.setdefault(name, types.ModuleType(name))
    sys.modules["segment_anything"].SamAutomaticMaskGenerator = object
    sys.modules["segment_anything"].SamPredictor = object
    sys.modules["segment_anything"].sam_model_registry = {}
    sys.modules["groundingdino.util.inference"].Model = object
    import grounded_SAM_masks
    return grounded_SAM_masks


def test_rotated_detection_is_stored_in_original_orientation():
    module = _import_module()
    original = np.zeros((2, 6, 9), dtype=bool)  # 2 masks on a 6x9 (H x W) image
    original[0, 1:3, 5:8] = True
    original[1, 4, 0] = True
    # cv2.ROTATE_90_CLOCKWISE == np.rot90(k=-1) on the (H, W) axes
    detected_on_rotated = np.stack([np.rot90(m, k=-1) for m in original])
    stored = module.mask_to_storage(torch.from_numpy(detected_on_rotated.copy()), True)
    assert stored.shape == original.shape
    assert torch.equal(stored, torch.from_numpy(original))


def test_unrotated_detection_is_stored_as_is():
    module = _import_module()
    masks = torch.from_numpy(np.random.default_rng(0).random((3, 4, 5)) > 0.5)
    assert torch.equal(module.mask_to_storage(masks, False), masks)


def test_class_token_spans_cover_each_class_once_in_order():
    module = _import_module()
    classes = ["chair", "table", "trash can", "can"]
    caption = ". ".join(classes) + "."
    spans = module.class_token_spans(caption, classes)
    assert [caption[a:b] for [[a, b]] in spans] == classes
    assert spans[3][0][0] > spans[2][0][0]  # "can" is not matched inside "trash can"

"""Square observation crops and the class-size rule that sets their extent.

Ported from the September observation stack (``prior_crop`` / ``point_prior_crop``
in the archived ``object_verification.model_adapter``) without the model-spec and
hash validation around it. The formula is the teacher's "comfort zone": choose a
crop side so that an object of the class's typical metric size covers about a
third of the frame, i.e. ``1.5 * focal * diagonal_m / depth``.

Affine mapping between image and crop coordinates lives in ``CropTransform`` so a
mask produced on the crop can be put back on the original frame.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np


@dataclass(frozen=True)
class CropTransform:
    image_shape: tuple[int, int]
    left: int
    top: int
    width: int
    height: int
    requested_side: float | None = None

    def __post_init__(self) -> None:
        height, width = (int(v) for v in self.image_shape)
        if min(height, width, self.width, self.height) <= 0:
            raise ValueError("crop and image dimensions must be positive")
        object.__setattr__(self, "image_shape", (height, width))
        for name in ("left", "top", "width", "height"):
            object.__setattr__(self, name, int(getattr(self, name)))

    def image_to_crop_points(self, points: Any) -> np.ndarray:
        return np.asarray(points, dtype=float).reshape(-1, 2) - [self.left, self.top]

    def crop_to_image_points(self, points: Any) -> np.ndarray:
        return np.asarray(points, dtype=float).reshape(-1, 2) + [self.left, self.top]

    def image_to_crop_box(self, box: Sequence[float], *, clip: bool = False) -> tuple[float, ...]:
        value = self.image_to_crop_points(np.asarray(box).reshape(2, 2))
        if clip:
            value[:, 0] = np.clip(value[:, 0], 0, self.width)
            value[:, 1] = np.clip(value[:, 1], 0, self.height)
        return tuple(float(v) for v in value.reshape(-1))

    def extract(self, image_rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return the crop (padding outside the image) and its valid-pixel mask."""
        image = np.asarray(image_rgb)
        if image.shape != self.image_shape + (3,):
            raise ValueError("RGB shape does not match the crop geometry")
        crop = np.full((self.height, self.width, 3), 127, dtype=np.uint8)
        valid = np.zeros((self.height, self.width), dtype=bool)
        x0 = max(0, self.left)
        y0 = max(0, self.top)
        x1 = min(self.image_shape[1], self.left + self.width)
        y1 = min(self.image_shape[0], self.top + self.height)
        if x1 > x0 and y1 > y0:
            crop[y0 - self.top:y1 - self.top, x0 - self.left:x1 - self.left] = image[y0:y1, x0:x1]
            valid[y0 - self.top:y1 - self.top, x0 - self.left:x1 - self.left] = True
        return crop, valid

    def mask_to_image(self, mask: np.ndarray) -> np.ndarray:
        """Place a crop-space mask back on the full image (out-of-crop dropped)."""
        value = np.asarray(mask, dtype=bool)
        if value.shape != (self.height, self.width):
            raise ValueError("crop mask shape mismatch")
        full = np.zeros(self.image_shape, dtype=bool)
        x0 = max(0, self.left)
        y0 = max(0, self.top)
        x1 = min(self.image_shape[1], self.left + self.width)
        y1 = min(self.image_shape[0], self.top + self.height)
        if x1 > x0 and y1 > y0:
            full[y0:y1, x0:x1] = value[y0 - self.top:y1 - self.top, x0 - self.left:x1 - self.left]
        return full


def square_crop(image_shape: Sequence[int], center_xy: Sequence[float], requested: float) -> CropTransform:
    height, width = int(image_shape[0]), int(image_shape[1])
    side = int(min(max(math.ceil(float(requested)), 64), max(height, width)))
    cx, cy = (float(v) for v in center_xy)
    left = int(math.floor(cx)) - side // 2
    top = int(math.floor(cy)) - side // 2
    return CropTransform((height, width), left, top, side, side, float(requested))


def box_crop(image_shape: Sequence[int], box_xyxy: Sequence[float], requested: float) -> CropTransform:
    box = np.asarray(box_xyxy, dtype=float)
    center = (box[:2] + box[2:]) / 2
    return square_crop(image_shape, center, requested)


def prior_side(focal: float, diagonal_m: float, depth_m: float) -> float:
    """Crop side that makes a class-typical object span about a third of the crop."""
    if not (focal > 0 and diagonal_m > 0 and depth_m > 0):
        raise ValueError("focal, class diagonal and depth must be positive")
    return 1.5 * float(focal) * float(diagonal_m) / float(depth_m)

"""Actual image domains and foreground coverage, separate from prompt reliability."""
from __future__ import annotations

from collections.abc import Mapping

import numpy as np


def actual_observed_domain(arrays: Mapping, actual_input: Mapping | None = None) -> np.ndarray:
    """Recover the RGB domain without treating hard/alpha IDs as visible pixels.

    Some old observations stored a whole-image ``observed_pixels`` array even
    though SAM saw a crop. Other observations used that name for a filtered
    known domain. An explicit actual domain, then the actual crop, take priority.
    """
    mask = np.asarray(arrays["sam"])
    if mask.ndim != 2:
        raise ValueError("SAM mask must use original H by W image coordinates")
    shape = mask.shape
    if "actual_observed_pixels" in arrays:
        domain = np.asarray(arrays["actual_observed_pixels"], dtype=bool)
    else:
        crop = (actual_input or {}).get("crop")
        if crop:
            if "image_shape" in crop and tuple(crop["image_shape"]) != shape:
                raise ValueError("Actual crop and SAM mask image shapes differ")
            coordinates = [crop[key] for key in ("left", "top", "width", "height")]
            if any(not np.isfinite(v) or int(v) != v for v in coordinates):
                raise ValueError("Actual crop coordinates must be finite integers")
            left, top, width, height = map(int, coordinates)
            if width <= 0 or height <= 0:
                raise ValueError("Actual crop dimensions must be positive")
            domain = np.zeros(shape, bool)
            x0, y0 = max(0, left), max(0, top)
            x1, y1 = min(shape[1], left + width), min(shape[0], top + height)
            if x1 > x0 and y1 > y0:
                domain[y0:y1, x0:x1] = True
        elif "observed_pixels" in arrays:
            domain = np.asarray(arrays["observed_pixels"], dtype=bool)
        else:
            raise ValueError("Observation needs an actual domain, actual crop, or saved observed pixels")
    if domain.shape != shape:
        raise ValueError("Observed pixels and SAM mask image shapes differ")
    return domain.copy()


def _erode(mask: np.ndarray, iterations: int) -> np.ndarray:
    """The 2-D cross erosion used by the historical foreground intervention."""
    result = np.asarray(mask, dtype=bool)
    for _ in range(iterations):
        padded = np.pad(result, 1, constant_values=False)
        result = (padded[1:-1, 1:-1] & padded[:-2, 1:-1] & padded[2:, 1:-1]
                  & padded[1:-1, :-2] & padded[1:-1, 2:])
    return result


def coverage_foreground(
    mask, observed_pixels, contributor_ids, max_contribution, opacity,
    unknown_ids=(), *, erosion_iterations: int = 2,
) -> np.ndarray:
    """Foreground eligible for missing-coverage scoring, not a new hard claim.

    Unlike reliable prompts, measured foreground need not have a single
    Gaussian contributing at least half the pixel opacity. The opacity,
    actual-domain, boundary and existing occlusion exclusions remain in place.
    """
    mask = np.asarray(mask, bool)
    observed = np.asarray(observed_pixels, bool)
    ids = np.asarray(contributor_ids)
    maximum, opacity = np.asarray(max_contribution), np.asarray(opacity)
    if mask.ndim != 2 or any(a.shape != mask.shape for a in (observed, ids, maximum, opacity)):
        raise ValueError("Coverage inputs must share original H by W image coordinates")
    if ids.dtype.kind not in "iu":
        raise ValueError("Contributor IDs must be integers")
    if not isinstance(erosion_iterations, int) or erosion_iterations < 0:
        raise ValueError("Erosion iterations must be a nonnegative integer")
    visible = (ids >= 0) & (maximum > 0) & (opacity >= .5)
    return (_erode(observed, erosion_iterations) & _erode(mask, erosion_iterations)
            & visible & ~np.isin(ids, unknown_ids))


def coverage_counts(foreground, contributor_ids, gaussian_count: int) -> np.ndarray:
    """Count each eligible foreground pixel once for its saved contributor ID."""
    foreground, ids = np.asarray(foreground, bool), np.asarray(contributor_ids)
    if foreground.shape != ids.shape or ids.dtype.kind not in "iu":
        raise ValueError("Foreground and integer contributor IDs must share image coordinates")
    selected = ids[foreground]
    if gaussian_count < 0 or np.any(selected < 0) or np.any(selected >= gaussian_count):
        raise ValueError("Coverage contributor outside the Gaussian domain")
    return np.bincount(selected, minlength=gaussian_count)

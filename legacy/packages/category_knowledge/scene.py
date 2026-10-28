"""Original-scene candidate export and the existing frozen native renderer."""
from pathlib import Path
import numpy as np

from .geometry import select_candidate_ids


def read_scene_xyz(path):
    path = Path(path)
    if path.suffix.lower() == ".ply":
        from plyfile import PlyData
        vertex = PlyData.read(path)["vertex"]
        xyz = np.column_stack([vertex[name] for name in ("x", "y", "z")])
    elif path.suffix.lower() == ".npy":
        xyz = np.load(path, allow_pickle=False, mmap_mode="r")
    else:
        with np.load(path, allow_pickle=False) as data:
            xyz = data["xyz"].copy()
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all():
        raise ValueError("scene coordinates must be finite [N,3] in original row order")
    return xyz


def export_candidates(scene_xyz, target, output, *, source_ids=(), camera_evidence=(),
                      neighborhood_radius=None, k_neighbors=16, current_owner=None):
    """Recall source and lifted target/external masks, then a local spatial ring."""
    lifted = []
    for row in camera_evidence:
        if row.get("camera_uid") in set(target.excluded_camera_ids):
            raise ValueError("evaluation camera cannot influence the candidate domain")
        visible = np.asarray(row["visible_mass"])
        mass = np.maximum(row["target_mass"], row.get("external_mass", np.zeros_like(visible)))
        fraction = np.divide(mass, visible, out=np.zeros_like(mass, dtype=float), where=visible > 0)
        # Existing G2 lifting convention; this is candidate recall only.
        lifted.extend(np.asarray(row["original_ids"])[(mass >= .5) & (fraction >= .5)])
    original = select_candidate_ids(scene_xyz, target.initial_g2_ids, source_ids=source_ids,
                                    lifted_ids=np.asarray(lifted, np.int64),
                                    neighborhood_radius=neighborhood_radius, k_neighbors=k_neighbors)
    arrays = {"original_ids": original, "xyz": np.asarray(scene_xyz)[original]}
    if current_owner is not None:
        owner = np.asarray(current_owner, np.int64)
        if owner.shape != (len(scene_xyz),):
            raise ValueError("scene ownership must align to every original Gaussian")
        arrays["current_owner"] = owner[original]
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **arrays)
    return arrays


def make_region_overlay(rgb, contributor_ids, graph, output):
    """Draw original-ID-linked leaf region labels for the Qwen visual request."""
    from PIL import Image, ImageDraw
    image = np.asarray(rgb, np.uint8).copy()
    contributor_ids = np.asarray(contributor_ids, np.int64)
    if image.shape[:2] != contributor_ids.shape or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("RGB and contributor pixels must share the same camera raster")
    labels = np.full(contributor_ids.shape, -1, np.int64)
    order = np.argsort(graph.original_ids)
    sorted_ids = graph.original_ids[order]
    if len(sorted_ids):
        position = np.searchsorted(sorted_ids, contributor_ids)
        valid = (contributor_ids >= 0) & (position < len(sorted_ids))
        valid &= sorted_ids[np.minimum(position, len(sorted_ids) - 1)] == contributor_ids
        labels[valid] = graph.point_regions[order[position[valid]]]
    rng = np.random.default_rng(0)
    colors = rng.integers(50, 240, size=(graph.region_count, 3), dtype=np.uint8)
    for region in np.unique(labels[labels >= 0]):
        mask = labels == region
        image[mask] = (.55 * image[mask] + .45 * colors[region]).astype(np.uint8)
    canvas = Image.fromarray(image)
    draw = ImageDraw.Draw(canvas)
    marked = []
    for region in np.unique(labels[labels >= 0]):
        ys, xs = np.nonzero(labels == region)
        if len(xs) < 4:
            continue
        x, y = int(np.median(xs)), int(np.median(ys))
        draw.text((x, y), str(region), fill="white", stroke_width=2, stroke_fill="black")
        marked.append(int(region))
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output)
    return {"path": str(output), "region_ids": np.unique(labels[labels >= 0]).tolist(),
            "marked_region_ids": marked, "region_overlay": True, "target_uid": graph.target_uid}


class FrozenSceneObserver:
    """Runs only in the existing native rasterizer environment, on one GPU."""
    def __init__(self, spec_path, assets_path):
        from category_priors.object_verification.frozen_scene import FrozenSceneAssets, NativeMeasurementRenderer
        self.assets = FrozenSceneAssets.load(spec_path, assets_path)
        from experiments.observation_correction.renderer_compat import install
        self.renderer_compat = install()
        self.renderer = NativeMeasurementRenderer(self.assets)
        self.cameras = {camera.uid: camera for camera in self.assets.cameras}

    def measure(self, camera_uid, target_masks, external_masks=()):
        from .observations import measure_camera_masks
        camera = self.cameras[camera_uid]
        def measure(mask):
            value = self.renderer.alpha(camera, np.asarray(mask, bool)[None], np.ones_like(mask, bool))
            # Native alpha gradients have small floating point drift. Preserve
            # their nonnegative canonical denominator, clamp only to its range.
            visible = np.maximum(value.visible_mass, 0.)
            inside = np.clip(value.inside_mass[0], 0., visible)
            return {"original_ids": np.arange(len(visible), dtype=np.int64),
                    "inside": inside, "visible": visible}
        return measure_camera_masks(camera_uid, target_masks, external_masks, measure)

    def project(self, camera_uid, members):
        from PIL import Image
        camera = self.cameras[camera_uid]
        rgb = np.asarray(Image.open(camera.image_path).convert("RGB"))
        original, maximum, opacity = self.renderer.contributors(camera, rgb)
        return {"rgb": rgb, "mask": (maximum > 0) & (opacity > 0) & np.isin(original, members),
                "original_ids": original, "maximum": maximum, "opacity": opacity}

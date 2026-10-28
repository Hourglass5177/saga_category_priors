"""Existing frozen render/SAM/Alpha-CLIP adapters for the small comparison."""
from __future__ import annotations

from collections import OrderedDict
import gc
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

from .common import OUTPUT, old_plan, read, relocate, snapshot_npz, write
from .data import scene_spec


class SceneRuntime:
    """Read one reconstruction; allocate the native renderer only when needed."""

    def __init__(self, scene_id, root=OUTPUT):
        from plyfile import PlyData
        from category_priors.object_verification.artifacts import digest, file_digest
        from category_priors.object_verification.frozen_scene import (
            infer_sh_degree, load_text_cameras,
        )

        self.sid = self.scene_id = scene_id
        self.spec = scene_spec(scene_id)
        self.folder = Path(root) / "场景" / scene_id
        self.folder.mkdir(parents=True, exist_ok=True)
        vertices = PlyData.read(self.spec["gaussians"])["vertex"]
        self.xyz = np.column_stack([vertices[name] for name in ("x", "y", "z")])
        dc = np.column_stack([vertices[f"f_dc_{i}"] for i in range(3)])
        self.rgb = np.clip(.5 + .28209479177387814 * dc, 0., 1.).astype(np.float32)
        sh_degree = infer_sh_degree(vertices.data.dtype.names)
        sparse, images = self.spec["sparse_root"], self.spec["rgb_root"]
        registered = {
            str(path): file_digest(path)
            for path in (
                sparse / "cameras.txt", sparse / "images.txt",
                *sorted(path for path in images.iterdir() if path.is_file()),
            )
        }
        # These four existing reconstructions use metres and the historical
        # centered-principal renderer; load_text_cameras preserves that rule.
        cameras = load_text_cameras(
            sparse, images, scene_id=scene_id, scale_m_per_unit=1.,
            registered_files=registered,
        )
        self.cameras = {camera.image_name: camera for camera in cameras}
        self.assets = SimpleNamespace(
            xyz_scene=self.xyz, point_cloud_path=str(self.spec["gaussians"]),
            sh_degree=sh_degree, scale_m_per_unit=1., cameras=cameras,
            identity_sha256=digest({
                "scene": scene_id,
                "gaussians": file_digest(self.spec["gaussians"]),
                "camera_registry": cameras,
            }),
        )
        self.data_cache = OrderedDict()
        self.occluded_cache = {}
        self._renderer = None
        cache_identity = self.folder / "贡献" / "identity.json"
        identity = {"scene_input_sha256": self.assets.identity_sha256}
        if cache_identity.exists() and read(cache_identity) != identity:
            raise ValueError("Contributor cache belongs to a different reconstruction")
        write(cache_identity, identity)

    def _frame(self, frame):
        return Path(str(frame).rsplit(":", 1)[-1]).stem

    @property
    def renderer(self):
        if self._renderer is None:
            from category_priors.object_scope.alpha_clip_model import _require_lease
            from category_priors.object_verification.frozen_scene import NativeMeasurementRenderer
            from .renderer_compat import install
            _require_lease()
            compatibility = install()
            self._renderer = NativeMeasurementRenderer(self.assets)
            self._renderer.identity["contributor_return_adapter"] = compatibility
        return self._renderer

    def data(self, frame):
        from PIL import Image

        frame = self._frame(frame)
        if frame in self.data_cache:
            self.data_cache.move_to_end(frame)
            return self.data_cache[frame]
        camera = self.cameras[frame]
        with Image.open(camera.image_path) as image:
            rgb = np.array(image.convert("RGB"))
        path = self.folder / "贡献" / (frame + ".npz")
        if path.exists():
            with np.load(path, allow_pickle=False) as saved:
                ids, maximum, opacity = (saved[key].copy()
                                         for key in ("ids", "maximum", "opacity"))
        else:
            ids, maximum, opacity = self.renderer.contributors(camera, rgb)
            snapshot_npz(path, ids=ids, maximum=maximum, opacity=opacity)
        shape = rgb.shape[:2]
        if any(array.shape != shape for array in (ids, maximum, opacity)):
            raise ValueError("RGB/contributor axes differ: " + frame)
        if (ids.dtype.kind not in "iu" or np.any(ids < -1)
                or np.any(ids >= len(self.xyz))
                or not np.isfinite(maximum).all() or not np.isfinite(opacity).all()):
            raise ValueError("Invalid contributor IDs or weights: " + frame)
        positive = (ids >= 0) & (maximum > 0) & (opacity > 0)
        data = dict(
            rgb=rgb, ids=ids, maximum=maximum, opacity=opacity, positive=positive,
            reliable=positive & (opacity >= .5) & (maximum >= .5 * opacity),
        )
        self.data_cache[frame] = data
        while len(self.data_cache) > 5:
            self.data_cache.popitem(last=False)
        return data

    def project(self, frame, members):
        data = self.data(frame)
        return data["positive"] & np.isin(data["ids"], members)

    def unknown_ids(self, frame):
        from experiments.object_explanation_v2.phone_foreground import hidden_points

        frame = self._frame(frame)
        if frame not in self.occluded_cache:
            camera, data = self.cameras[frame], self.data(frame)
            hidden = hidden_points(
                self.xyz,
                (np.asarray(camera.rotation), np.asarray(camera.translation),
                 [camera.fx, camera.fy]),
                data["ids"], data["reliable"], camera.scale_m_per_unit,
            )
            self.occluded_cache[frame] = np.flatnonzero(hidden)
        return self.occluded_cache[frame]

    def alpha(self, frame, masks, valid):
        from category_priors.object_verification.measurement import AlphaMeasurement

        frame = self._frame(frame)
        mass = self.renderer.alpha(self.cameras[frame], masks, valid)
        unknown = self.unknown_ids(frame)
        inside, visible = mass.inside_mass.copy(), mass.visible_mass.copy()
        inside[:, unknown] = 0.
        visible[unknown] = 0.
        return AlphaMeasurement(inside, visible, mass.valid_pixels)

    def close(self):
        self._renderer = None
        self.data_cache.clear()
        self.occluded_cache.clear()
        gc.collect()
        import torch
        if torch.cuda.is_initialized():
            torch.cuda.empty_cache()


class Models:
    """One frozen model pair, with the original region-classification code."""

    def __init__(self, root=OUTPUT):
        # Pure-Python compatibility dependencies stay local to this run.
        dependencies = Path(root) / "运行/deps"
        if dependencies.is_dir() and str(dependencies) not in sys.path:
            sys.path.insert(0, str(dependencies))
        import torch
        from category_priors.object_scope.alpha_clip_model import load_local_alpha_clip
        from category_priors.object_scope.native_models import load_sam
        from category_priors.object_verification.model_adapter import InjectedModelAdapter

        self.np, self.torch = np, torch
        self.out = Path(root)
        self.plan = old_plan()
        self.stats = dict(semantic_count=0, semantic_seconds=0.)
        self.data_cache = OrderedDict()
        self.image_paths = {}
        self.alpha = load_local_alpha_clip(
            relocate(read(self.plan["alpha_spec"])), device="cuda",
        )
        loaded = load_sam(relocate(read(self.plan["sam_spec"])), device="cuda")
        self.predictor = loaded.predictor
        self.sam = InjectedModelAdapter(sam_predictor=self.predictor)
        self.sam_identity = loaded.identity
        with torch.inference_mode():
            tokens = self.alpha.tokenize(
                [f"a photo of a {name}." for name in self.plan["classes32"]]
            ).to("cuda")
            self.text_features = self.alpha.model.encode_text(tokens).float().cpu().numpy()
        self.out.mkdir(parents=True, exist_ok=True)
        np.save(self.out / "text_features.npy", self.text_features)
        write(self.out / "model_identity.json", {
            "sam": loaded.identity, "alpha_clip": self.alpha.runtime_identity,
            "classes32": self.plan["classes32"],
        })

    def data(self, uid):
        """RGB-only interface needed by the unmodified legacy classifier."""
        from PIL import Image

        if uid not in self.data_cache:
            with Image.open(self.image_paths[uid]) as image:
                self.data_cache[uid] = {"rgb": np.array(image.convert("RGB"))}
        self.data_cache.move_to_end(uid)
        while len(self.data_cache) > 5:
            self.data_cache.popitem(last=False)
        return self.data_cache[uid]

    def classify(self, scene, frame, mask):
        from run_effective_repair import Runtime

        frame = scene._frame(frame)
        camera = scene.cameras[frame]
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != (camera.height, camera.width):
            raise ValueError("Semantic mask must use the original RGB coordinates")
        self.image_paths[camera.uid] = camera.image_path
        return Runtime.classify(self, camera.uid, mask)

    def close(self):
        self.data_cache.clear()
        self.image_paths.clear()
        self.sam = self.predictor = self.alpha = None
        gc.collect()
        if self.torch.cuda.is_initialized():
            self.torch.cuda.empty_cache()

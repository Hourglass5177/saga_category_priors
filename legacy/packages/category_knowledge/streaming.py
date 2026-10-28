"""Bounded object loading and deterministic, lazy annotated training examples."""
from __future__ import annotations

from collections import OrderedDict, defaultdict
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from .geometry import normalization_parameters
from .io import load_bundle, read_json
from .pooling import pool_annotated_features
from .samples import (AugmentationConfig, _annotation_source, _exact_part_map, _features,
                      _make_one, load_calibration_samples, physical_uid)
from .types import KnowledgeGraph


def stable_seed(*values):
    return int.from_bytes(sha256(json.dumps(values, sort_keys=True).encode()).digest()[:8], "little")


@dataclass(frozen=True)
class ObjectRecord:
    uid: str
    physical_object_uid: str
    concept: str
    split: str
    path: Path
    dataset: str
    text_dim: int


class IndexedKnowledgeStore:
    """Read only object metadata up front; hold a bounded LRU of training views.

    Sparse feature entries carry original point_indices. Bundles keep the full
    annotated geometry, while the view joins coordinates/labels/features by
    those indices and corrects stratified sampling using per-part frequencies.
    """

    def __init__(self, bank, feature_index, *, max_cached_objects=8, max_cache_bytes=256 * 1024 ** 2,
                 expected_objects=None, concepts=None, required_text_dim=None):
        self.bank, self.feature_index_path = Path(bank), Path(feature_index)
        self.max_cached_objects, self.max_cache_bytes = int(max_cached_objects), int(max_cache_bytes)
        if self.max_cached_objects < 1 or self.max_cache_bytes < 1:
            raise ValueError("cache limits must be positive")
        index = read_json(self.bank / "index.json")
        feature_index_data = read_json(self.feature_index_path)
        self.features = feature_index_data.get("features", feature_index_data)
        self.records = {}
        digest = sha256()
        digest.update((self.bank / "index.json").read_bytes())
        digest.update(self.feature_index_path.read_bytes())
        requested = None if concepts is None else {str(x).casefold() for x in concepts}
        for row in index["graphs"]:
            path = self.bank / row["path"]
            raw = (path / "object.json").read_bytes()
            payload = json.loads(raw.decode("utf-8-sig"))
            if payload.get("kind") != "KnowledgeGraph" or payload.get("schema_version") != 1:
                raise ValueError(f"invalid graph bundle: {path}")
            fields = payload["fields"]
            metadata, provenance = fields.get("metadata", {}), fields.get("provenance", {})
            concept, uid = fields["concept"], fields["uid"]
            if requested is not None and concept.casefold() not in requested:
                continue
            if row.get("uid", uid) != uid or uid in self.records:
                raise ValueError("bank index and graph IDs must be unique and aligned")
            split = str(metadata.get("split", "")).casefold()
            split = {"val": "validation", "valid": "validation", "training": "train"}.get(split, split)
            if split not in {"train", "validation"}:
                raise ValueError(f"{uid}: explicit train/validation split required")
            physical = provenance.get("physical_object_uid", metadata.get("physical_object_uid"))
            if not isinstance(physical, str) or not physical.strip():
                raise ValueError(f"{uid}: explicit physical_object_uid required")
            annotation = provenance.get("annotation_source", metadata.get("annotation_source", ""))
            if not annotation or any(x in annotation.casefold() for x in ("cluster", "predicted", "pseudo")):
                raise ValueError(f"{uid}: annotated source required")
            if metadata.get("training_role") == "semantic_adapter_only":
                raise ValueError("semantic-only H5 adapters cannot supply instance/hierarchy training labels")
            text_dim = int(metadata.get("text_encoder", {}).get("text_dim", 0))
            if required_text_dim is not None and text_dim != required_text_dim:
                raise ValueError(f"{uid}: frozen text metadata must declare dimension {required_text_dim}")
            if uid not in self.features:
                raise ValueError(f"missing frozen point features for {uid}")
            self.records[uid] = ObjectRecord(uid, physical, concept, split, path,
                                             provenance.get("dataset", ""), text_dim)
            digest.update(raw)
            for asset in [path / "arrays.npz", *self._feature_paths(uid)]:
                stat = asset.stat()
                digest.update(f"{asset.resolve()}:{stat.st_size}:{stat.st_mtime_ns}".encode())
        if not self.records or (expected_objects is not None and len(self.records) != expected_objects):
            raise ValueError(f"expected {expected_objects} objects, found {len(self.records)}")
        self.physical_by_split = {split: {r.physical_object_uid for r in self.records.values() if r.split == split}
                                  for split in ("train", "validation")}
        if not all(self.physical_by_split.values()):
            raise ValueError("both official train and validation objects are required")
        if self.physical_by_split["train"] & self.physical_by_split["validation"]:
            raise ValueError("physical object leakage across declared splits")
        self.fingerprint = digest.hexdigest()
        self.cache = OrderedDict()
        self.cache_bytes = self.loads = self.peak_cached_objects = self.peak_cache_bytes = 0

    def _path(self, value):
        path = Path(value)
        return path if path.is_absolute() else self.feature_index_path.parent / path

    def _feature_paths(self, uid):
        entry = self.features[uid]
        if isinstance(entry, str):
            return [self._path(entry)]
        if not isinstance(entry, dict) or not entry.get("path") or not entry.get("point_indices"):
            raise ValueError(f"{uid}: sparse feature entry requires path and point_indices")
        return [self._path(entry["path"]), self._path(entry["point_indices"])]

    def get(self, uid):
        if uid in self.cache:
            self.cache.move_to_end(uid)
            return self.cache[uid][0]
        record = self.records[uid]
        graph = load_bundle(record.path, KnowledgeGraph)
        if physical_uid(graph) != record.physical_object_uid:
            raise ValueError("object metadata changed while loading")
        _annotation_source(graph)
        paths = self._feature_paths(uid)
        features = np.asarray(np.load(paths[0], allow_pickle=False, mmap_mode="r"), np.float32)
        original_count = len(graph.points)
        full_normalization = normalization_parameters(graph.points)
        if len(paths) == 2:
            indices = np.load(paths[1], allow_pickle=False)
            if (indices.ndim != 1 or indices.dtype.kind not in "iu" or not len(indices)
                    or np.any(indices < 0) or np.any(indices >= original_count)
                    or len(np.unique(indices)) != len(indices)):
                raise ValueError(f"{uid}: point_indices must be unique original point rows")
            indices = indices.astype(np.int64)
            full_counts = np.bincount(graph.point_parts, minlength=len(graph.part_names))
            labels = graph.point_parts[indices].copy()
            sampled_counts = np.bincount(labels, minlength=len(graph.part_names))
            if np.any((full_counts > 0) & (sampled_counts == 0)):
                raise ValueError(f"{uid}: stratified frozen features omitted an annotated surface part")
            weights = full_counts[labels] / sampled_counts[labels]
            graph.points, graph.point_parts = graph.points[indices].copy(), labels
        else:
            indices, weights = np.arange(original_count), np.ones(original_count)
        graph.metadata.update(source_point_indices=indices.tolist(), point_sample_weights=weights.tolist(),
                              full_point_count=original_count, feature_sampling="stratified_annotation_rows" if len(paths) == 2 else "all_rows",
                              full_object_normalization=full_normalization,
                              full_reference_geometry_preserved=True)
        features = _features(graph, {uid: features})
        graph.part_features, graph.feature_valid = pool_annotated_features(graph, features, point_weights=weights)
        self.loads += 1
        # Include metadata as well as ndarray payloads in the eviction budget.
        size = features.nbytes + sum(v.nbytes for v in vars(graph).values() if isinstance(v, np.ndarray))
        size += len(json.dumps(graph.metadata).encode())
        if size <= self.max_cache_bytes:
            while self.cache and (len(self.cache) >= self.max_cached_objects or self.cache_bytes + size > self.max_cache_bytes):
                _, (_, removed) = self.cache.popitem(last=False)
                self.cache_bytes -= removed
            self.cache[uid] = ((graph, features), size)
            self.cache_bytes += size
            self.peak_cached_objects = max(self.peak_cached_objects, len(self.cache))
            self.peak_cache_bytes = max(self.peak_cache_bytes, self.cache_bytes)
        return graph, features

    def stats(self):
        return {"cached_objects": len(self.cache), "cache_bytes": self.cache_bytes,
                "peak_cached_objects": self.peak_cached_objects, "peak_cache_bytes": self.peak_cache_bytes,
                "objects_loaded": self.loads}


class ObjectSampleSource:
    """Yield one augmentation at a time, with validation fixed across epochs."""

    def __init__(self, store, split, *, augmentations=4, seed=0, config=None):
        if split not in {"train", "validation"} or not isinstance(augmentations, int) or augmentations < 1:
            raise ValueError("explicit split and positive integer augmentations required")
        self.store, self.split, self.augmentations, self.seed = store, split, augmentations, seed
        self.config = config or AugmentationConfig()
        self.by_physical, self.by_concept = defaultdict(list), defaultdict(list)
        self.reference_by_concept, self.reference_uids = defaultdict(list), []
        for uid, record in store.records.items():
            if record.split == split:
                self.by_physical[record.physical_object_uid].append(uid)
                self.by_concept[record.concept.casefold()].append(uid)
            if record.split == "train":
                self.reference_by_concept[record.concept.casefold()].append(uid)
                self.reference_uids.append(uid)
        self.object_uids = sorted(self.by_physical)
        self.graph_uids = [uid for values in self.by_physical.values() for uid in values]
        for values in [*self.by_physical.values(), *self.by_concept.values(), *self.reference_by_concept.values()]:
            values.sort()
        self.reference_uids.sort()
        self.graph_uids.sort()

    def sample_count(self, physical):
        return len(self.by_physical[physical]) * self.augmentations

    def _choose(self, pool, physical, rng):
        # Rejection is O(1) for the full dataset; bounded fallback handles tiny fixtures.
        for _ in range(8):
            if not pool:
                return None
            uid = pool[int(rng.integers(len(pool)))]
            if self.store.records[uid].physical_object_uid != physical:
                return uid
        allowed = [uid for uid in pool if self.store.records[uid].physical_object_uid != physical]
        return allowed[int(rng.integers(len(allowed)))] if allowed else None

    def iter_object_samples(self, physical, epoch):
        effective_epoch = epoch if self.split == "train" else 0
        for uid in self.by_physical[physical]:
            query, query_features = self.store.get(uid)
            concept = query.concept.casefold()
            for augmentation in range(self.augmentations):
                rng = np.random.default_rng(stable_seed(self.seed, effective_epoch, uid, augmentation))
                cross_uid = self._choose(self.reference_by_concept[concept], physical, rng)
                cross_uid = cross_uid or self._choose(self.reference_uids, physical, rng)
                exact = _exact_part_map(query, query) if self.split == "train" else None
                use_exact = exact is not None and (augmentation % 2 == 0 or cross_uid is None)
                if use_exact:
                    reference, reference_features = query, query_features
                elif cross_uid is not None:
                    reference, reference_features = self.store.get(cross_uid)
                    exact = None
                else:
                    raise ValueError(f"{uid}: no independent training reference")
                foreign_uid = self._choose(self.by_concept[concept], physical, rng)
                foreign_uid = foreign_uid or self._choose(self.graph_uids, physical, rng)
                pool, lookup = [query], {query.uid: query_features, reference.uid: reference_features}
                if foreign_uid is not None:
                    foreign, foreign_features = self.store.get(foreign_uid)
                    pool.append(foreign)
                    lookup[foreign.uid] = foreign_features
                sample = _make_one(query, reference, pool, lookup, rng, self.config, augmentation, self.split,
                                   exact_part_map=exact if use_exact else None)
                sample.metadata.update(sampling_epoch=effective_epoch, reference_selection="uniform_other_object_same_concept_preferred")
                yield sample


class CalibrationSampleSource:
    """Existing reserved owner calibration, loaded one physical object at a time."""

    def __init__(self, manifest, reference, *, max_rows=2048, seed=0):
        path = Path(manifest)
        payload = read_json(path)
        rows = payload.get("samples", payload.get("observations", [])) if isinstance(payload, dict) else payload
        self.entries = defaultdict(list)
        for row in rows:
            row = dict(row)
            npz = Path(row["npz"])
            row["npz"] = str(npz if npz.is_absolute() else path.parent / npz)
            self.entries[row["physical_object_uid"]].append(row)
        self.object_uids = sorted(self.entries)
        self.reference, self.max_rows, self.seed = reference, max_rows, seed
        digest = sha256(path.read_bytes())
        for row in rows:
            npz = Path(row["npz"])
            npz = npz if npz.is_absolute() else path.parent / npz
            stat = npz.stat()
            digest.update(f"{npz.resolve()}:{stat.st_size}:{stat.st_mtime_ns}".encode())
        self.fingerprint = digest.hexdigest()

    def sample_count(self, physical):
        return len(self.entries[physical])

    def iter_object_samples(self, physical, epoch):
        yield from load_calibration_samples({"samples": self.entries[physical]}, self.reference,
                                             max_rows=self.max_rows, seed=stable_seed(self.seed, physical))


class CombinedSampleSource:
    def __init__(self, *sources):
        self.sources = {}
        for source in sources:
            for uid in source.object_uids:
                if uid in self.sources:
                    raise ValueError("combined sources contain duplicate physical objects")
                self.sources[uid] = source
        self.object_uids = sorted(self.sources)

    def sample_count(self, physical):
        return self.sources[physical].sample_count(physical)

    def iter_object_samples(self, physical, epoch):
        yield from self.sources[physical].iter_object_samples(physical, epoch)

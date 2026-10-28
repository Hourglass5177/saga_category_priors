"""Compact frozen-feature retrieval over a training-only indexed object bank."""
from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile

import numpy as np

from .retrieval import _words, scoped_reference
from .io import read_json


class StreamingReferenceIndex:
    """Cache one mean 448-vector per training graph; load only top candidates.

    Whole-object ranking is the same semantic-plus-frozen-feature score used by
    retrieve_references. Scoped/excluded branches are repooled by its existing
    scoped_reference adapter and streamed with only top-k graphs retained.
    No validation graph can enter this index.
    """

    def __init__(self, store, index_path=None, *, progress_callback=None):
        self.store = store
        self.uids = sorted(uid for uid, record in store.records.items() if record.split == "train")
        self.rows, self.means = [], None
        index_path = Path(index_path) if index_path is not None else None
        if index_path is not None and index_path.is_file():
            with np.load(index_path, allow_pickle=False) as arrays:
                metadata = json.loads(str(arrays["metadata"].item()))
                if metadata.get("store_fingerprint") == store.fingerprint and metadata.get("uids") == self.uids:
                    self.rows = metadata["rows"]
                    self.means = np.asarray(arrays["means"], np.float32)
                    if self.means.shape != (len(self.uids), 448) or not np.isfinite(self.means).all():
                        raise ValueError("invalid frozen retrieval mean index")
                    return
        means = []
        for number, uid in enumerate(self.uids, 1):
            record = store.records[uid]
            fields = read_json(record.path / "object.json")["fields"]
            metadata = fields.get("metadata", {})
            if metadata.get("partfield_query_sampling", {}).get("original_points_and_geometry_preserved") is True:
                # The batch extractor already pooled the same fp16 rows with
                # inverse stratum weights. Avoid rereading all 2048x448 rows.
                with np.load(record.path / "arrays.npz", allow_pickle=False) as arrays:
                    pooled = np.asarray(arrays["part_features"], np.float32)
                    valid = np.asarray(arrays["feature_valid"], bool)
                if pooled.shape != (len(fields["part_names"]), 448) or valid.shape != (len(pooled),) or not np.isfinite(pooled).all():
                    raise ValueError("invalid batch-pooled reference features")
                concept, names = fields["concept"], fields["part_names"]
            else:
                graph, _ = store.get(uid)
                pooled, valid, concept, names, metadata = (graph.part_features, graph.feature_valid,
                                                          graph.concept, graph.part_names, graph.metadata)
            mean = pooled[valid].mean(0) if valid.any() else np.zeros(448, np.float32)
            means.append(mean)
            self.rows.append({"uid": uid, "physical_object_uid": store.records[uid].physical_object_uid,
                              "concept": concept, "aliases": list(metadata.get("aliases", [])),
                              "part_names": list(names), "scope_projection_of": metadata.get("scope_projection_of")})
            if progress_callback and (number % 100 == 0 or number == len(self.uids)):
                progress_callback({"phase": "retrieval_index", "objects_done": number, "objects_total": len(self.uids)})
        self.means = np.asarray(means, np.float32)
        if index_path is not None:
            index_path.parent.mkdir(parents=True, exist_ok=True)
            metadata = json.dumps({"store_fingerprint": store.fingerprint, "uids": self.uids, "rows": self.rows})
            with tempfile.NamedTemporaryFile(dir=index_path.parent, prefix=index_path.name + ".", suffix=".tmp", delete=False) as stream:
                np.savez_compressed(stream, means=self.means, metadata=np.asarray(metadata))
                temporary = stream.name
            os.replace(temporary, index_path)

    def retrieve(self, target, regions, *, top_k=3, excluded_object_ids=()):
        if top_k < 1:
            raise ValueError("top_k must be positive")
        excluded = set(excluded_object_ids) | {target.target_uid}
        if target.metadata.get("physical_object_uid"):
            excluded.add(target.metadata["physical_object_uid"])
        queries = [_words(value) for value in target.category_hypotheses + [target.scope_node]]
        qvalid = bool(regions.feature_valid.any())
        q = regions.region_features[regions.feature_valid].mean(0) if qvalid else np.zeros(448, np.float32)
        qnorm = np.linalg.norm(q)
        fast_whole = (target.scope_kind == "whole" and not target.metadata.get("excluded_part_ids")
                      and not target.metadata.get("excluded_part_descriptions"))
        allow_cross = target.metadata.get("allow_cross_concept_fragments", False)
        best = []
        for number, row in enumerate(self.rows):
            if row["uid"] in excluded or row["physical_object_uid"] in excluded or row["scope_projection_of"] in excluded:
                continue
            terms = [row["concept"], *row["aliases"]]
            if target.scope_kind == "part":
                terms += row["part_names"]
            semantic = max((len(query & _words(term)) / max(1, len(query | _words(term)))
                            for query in queries for term in terms), default=0.)
            if semantic == 0 and not allow_cross:
                continue
            reference = None
            mean = self.means[number]
            if not fast_whole:
                graph, _ = self.store.get(row["uid"])
                reference = scoped_reference(graph, target)
                if reference is None:
                    continue
                terms = [graph.concept, *graph.metadata.get("aliases", [])]
                if target.scope_kind == "part":
                    terms += reference.part_names
                semantic = max((len(query & _words(term)) / max(1, len(query | _words(term)))
                                for query in queries for term in terms), default=0.)
                if semantic == 0 and not allow_cross:
                    continue
                mean = (reference.part_features[reference.feature_valid].mean(0) if reference.feature_valid.any()
                        else np.zeros(448, np.float32))
            similarity = float(q @ mean / max(qnorm * np.linalg.norm(mean), 1e-12)) if qvalid else 0.
            score = semantic + .1 * similarity
            best.append((score, row["uid"], reference))
            best.sort(key=lambda value: (-value[0], value[1]))
            del best[top_k:]
        return [reference if reference is not None else self.store.get(uid)[0] for _, uid, reference in best]

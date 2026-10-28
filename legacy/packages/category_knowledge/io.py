"""Small JSON/NPZ bundles for CPU contracts; no pickle or model imports."""
from __future__ import annotations

from dataclasses import fields, is_dataclass
import json
from pathlib import Path
import os
import tempfile

import numpy as np

from .types import (KnowledgeGraph, TargetState, RegionGraph, RelationEdge,
                    MatchResult, MembershipDecision)

TYPES = {cls.__name__: cls for cls in
         (KnowledgeGraph, TargetState, RegionGraph, MatchResult, MembershipDecision)}


def json_value(value):
    if is_dataclass(value):
        return {f.name: json_value(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): json_value(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_value(v) for v in value]
    return value


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(json_value(value), ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     prefix=path.name + ".", suffix=".tmp", delete=False) as f:
        f.write(text)
        temporary = f.name
    os.replace(temporary, path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def save_bundle(value, directory):
    """Write a typed object to DIRECTORY/{object.json,arrays.npz}."""
    kind = type(value).__name__
    if kind not in TYPES:
        raise TypeError(f"unsupported bundle type {kind}")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    data, arrays = {}, {}
    for field in fields(value):
        item = getattr(value, field.name)
        if isinstance(item, np.ndarray):
            arrays[field.name] = item
            data[field.name] = {"array": field.name}
        else:
            data[field.name] = json_value(item)
    with tempfile.NamedTemporaryFile(dir=directory, prefix="arrays.", suffix=".npz.tmp", delete=False) as stream:
        np.savez_compressed(stream, **arrays)
        temporary = stream.name
    os.replace(temporary, directory / "arrays.npz")
    write_json(directory / "object.json", {"schema_version": 1, "kind": kind, "fields": data})
    return directory


def load_bundle(directory, expected_type=None):
    directory = Path(directory)
    payload = read_json(directory / "object.json")
    if payload.get("schema_version") != 1 or payload.get("kind") not in TYPES:
        raise ValueError("unsupported category knowledge bundle")
    cls = TYPES[payload["kind"]]
    if expected_type is not None and cls is not expected_type:
        raise TypeError(f"expected {expected_type.__name__}, got {cls.__name__}")
    data = dict(payload["fields"])
    with np.load(directory / "arrays.npz", allow_pickle=False) as arrays:
        for name, item in data.items():
            if isinstance(item, dict) and set(item) == {"array"}:
                data[name] = arrays[item["array"]].copy()
    if "edges" in data:
        data["edges"] = [RelationEdge(**edge) for edge in data["edges"]]
    return cls(**data)


def load_knowledge_bank(directory):
    """Load an explicit index, or immediate child bundles, in stable order."""
    directory = Path(directory)
    index = directory / "index.json"
    if index.is_file():
        rows = read_json(index)
        paths = [directory / row["path"] for row in rows["graphs"]]
    else:
        paths = sorted(p.parent for p in directory.glob("*/object.json"))
    graphs = [load_bundle(path, KnowledgeGraph) for path in paths]
    if len({g.uid for g in graphs}) != len(graphs):
        raise ValueError("reference bank contains duplicate object IDs")
    return graphs

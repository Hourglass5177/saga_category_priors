"""Build the ScanNet++ mesh-aligned GT npz consumed by ``category_priors``.

The scan mesh (``mesh_aligned_0.05.ply``) supplies vertices in the same order
as ``segments.json``; ``segments_anno.json`` supplies overlapping segGroups.
An annotation segment can belong to several segGroups, so a single-label GT
must not silently keep the last (or smallest) one: strict IDs stay ``-1`` for
ambiguous vertices while every candidate ID remains in the CSR arrays.

Output ``<sid>.npz`` keys:

``coords``, ``semantic``, ``instance``
    The three keys read by ``category_priors.evaluator``.  ``instance`` is 0
    for stuff, 1..K for foreground objects, -1 for ambiguous/unannotated
    vertices; ``semantic`` is -1 for stuff, void, ambiguous, unannotated and
    out-of-vocabulary vertices.
``ambiguous_offsets``, ``ambiguous_ids``
    Per-vertex CSR: the allowed instance IDs of vertex ``i`` are
    ``ambiguous_ids[offsets[i]:offsets[i + 1]]`` (sorted).  This keeps all
    alternatives instead of truncating them.

Two vocabularies are supported:

``official84``
    The ordered 84-class ScanNet++ instance benchmark
    (``metadata/semantic_benchmark/top100_instance.txt``) after applying the
    benchmark's instance mapping.  This is the vocabulary of the official
    benchmark output.  ``phone``/``switch``/``lamp`` are not part of it.
``raw``
    The raw ScanNet++ instance-label list (``metadata/instance_classes.txt``;
    the shipped file has 2753 entries even though the dataset is usually
    described as having 2752 classes).  It keeps labels such as ``phone``,
    ``switch`` and ``lamp`` that are absent from the 84-class benchmark.

The mesh vertices are the GT coordinate domain.  ``--max-distance`` belongs to
an optional correspondence against a reconstructed Gaussian PLY; it never
filters or changes the GT arrays.

    python tools/scannetpp_gt.py --sid 684d4da1fe \
        --raw-root /mnt/3dgs-archive/scannetpp_raw \
        --vocab official84 --output outputs/scannetpp-gt
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

DEFAULT_RAW_ROOT = Path("/mnt/3dgs-archive/scannetpp_raw")
MESH_NAME = "mesh_aligned_0.05.ply"
VOCABULARIES = ("official84", "raw")
TARGET_CLASSES = (
    "cup",
    "socket",
    "phone",
    "speaker",
    "switch",
    "book",
    "lamp",
    "trash can",
)


def _read_lines(path: Path) -> list[str]:
    return [line for line in path.read_text(encoding="utf-8").splitlines() if line]


def _metadata(raw_root: str | Path) -> Path:
    return Path(raw_root) / "metadata"


def stuff_classes(raw_root: str | Path) -> set[str]:
    """Official semantic classes minus official instance classes."""
    metadata = _metadata(raw_root)
    semantics = set(_read_lines(metadata / "semantic_classes.txt"))
    instances = set(_read_lines(metadata / "instance_classes.txt"))
    return semantics - instances


def taxonomy84(raw_root: str | Path) -> tuple[list[str], dict[str, str], set[str]]:
    """Ordered 84 benchmark classes, raw->benchmark mapping, and stuff labels.

    Semantics are copied from the official ScanNet++ metadata; the benchmark map
    treats an empty CSV cell as identity and the literal ``None`` as excluded.
    """
    metadata = _metadata(raw_root)
    names = _read_lines(metadata / "semantic_benchmark/top100_instance.txt")
    if len(names) != 84 or len(set(names)) != 84:
        raise ValueError("Expected official ordered 84 instance classes")
    with (metadata / "semantic_benchmark/map_benchmark.csv").open(
        newline="", encoding="utf-8"
    ) as stream:
        mapping = {
            row["class"]: row["instance_map_to"].strip()
            for row in csv.DictReader(stream)
        }
    return names, mapping, stuff_classes(raw_root)


def taxonomy_raw(raw_root: str | Path) -> list[str]:
    """The raw ScanNet++ instance-label list, in its metadata file order."""
    names = _read_lines(_metadata(raw_root) / "instance_classes.txt")
    if not names:
        raise ValueError("Empty ScanNet++ instance class list")
    if len(names) != len(set(names)):
        raise ValueError("Repeated ScanNet++ raw instance class")
    return names


def load_taxonomy(
    raw_root: str | Path, vocab: str
) -> tuple[list[str], dict[str, str], set[str]]:
    if vocab == "official84":
        return taxonomy84(raw_root)
    if vocab == "raw":
        return taxonomy_raw(raw_root), {}, stuff_classes(raw_root)
    raise ValueError(f"Unknown vocabulary: {vocab!r}")


def segment_memberships(
    groups: list[dict],
    names: list[str],
    mapping: dict[str, str],
    stuff_classes: set[str],
) -> tuple[dict[int, set[int]], list[dict], list[int]]:
    """Turn segGroups into ``segment -> {instance IDs}`` plus object records.

    Stuff groups share the background instance ID 0; every other group gets a
    new foreground instance ID starting at 1.  All memberships are retained, so
    a segment appearing in several groups keeps every alternative.
    """
    name_to_id = {name: index for index, name in enumerate(names)}
    membership: dict[int, set[int]] = {}
    objects: list[dict] = []
    background_groups: list[int] = []
    seen: set = set()
    for group in groups:
        annotation_id = group["id"]
        if annotation_id in seen:
            raise ValueError("Repeated original annotation ID")
        seen.add(annotation_id)
        raw_label = group["label"]
        if raw_label in stuff_classes:
            instance_id = 0
            background_groups.append(annotation_id)
            class_id = -1
            class_name = None
            mapped = ""
        else:
            instance_id = len(objects) + 1
            # Official map_semantic.map_classes treats an empty CSV cell as an
            # identity mapping and the literal 'None' as an excluded label.
            mapped = mapping.get(raw_label, raw_label) or raw_label
            if mapped == "None":
                mapped = ""
            class_id = name_to_id.get(mapped, -1)
            class_name = mapped if mapped and class_id >= 0 else None
            objects.append(
                {
                    "instance_id": instance_id,
                    "annotation_id": annotation_id,
                    "object_id": group.get("objectId"),
                    "raw_label": raw_label,
                    "benchmark_label": mapped or None,
                    "class_name": class_name,
                    "class_id": class_id,
                    "original_segments": len(group["segments"]),
                }
            )
        for segment in group["segments"]:
            membership.setdefault(int(segment), set()).add(instance_id)
    return membership, objects, background_groups


def encode_memberships(
    segment_ids: np.ndarray,
    membership: dict[int, set[int]],
    valid: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Encode per-vertex candidate instance IDs as strict IDs plus CSR.

    ``strict`` is the only candidate ID when there is exactly one, else -1.
    There is no maximum label count: ambiguous and unknown points never fall
    back to background.
    """
    segment_ids = np.asarray(segment_ids)
    valid = (
        np.ones(len(segment_ids), dtype=bool)
        if valid is None
        else np.asarray(valid, dtype=bool)
    )
    if valid.shape != segment_ids.shape:
        raise ValueError("valid mask and segment ids differ in shape")
    unique, inverse = np.unique(segment_ids, return_inverse=True)
    alternatives = [sorted(membership.get(int(segment), ())) for segment in unique]
    lengths = np.asarray([len(row) for row in alternatives], dtype=np.int64)[inverse]
    lengths[~valid] = 0
    offsets = np.concatenate(([0], np.cumsum(lengths, dtype=np.int64)))
    values = np.empty(offsets[-1], dtype=np.int32)
    strict = np.full(len(segment_ids), -1, dtype=np.int64)
    for index, position in enumerate(inverse):
        if lengths[index]:
            candidates = alternatives[position]
            values[offsets[index] : offsets[index + 1]] = candidates
            if len(candidates) == 1:
                strict[index] = candidates[0]
    return strict, offsets, values


def read_mesh_xyz(path: str | Path) -> np.ndarray:
    """Read PLY x/y/z in file order (the mesh vertex order)."""
    try:
        from plyfile import PlyData
    except ImportError as exc:  # pragma: no cover - environment-specific
        raise RuntimeError("Reading ScanNet++ meshes requires plyfile") from exc
    mesh = PlyData.read(str(path), mmap="r")
    vertex = mesh["vertex"]
    xyz = np.column_stack([vertex[axis] for axis in ("x", "y", "z")])
    return np.asarray(xyz, dtype=np.float64)


def read_scene(
    raw_root: str | Path, sid: str
) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    scans = Path(raw_root) / "data" / sid / "scans"
    mesh_path = scans / MESH_NAME
    segments_path = scans / "segments.json"
    annotations_path = scans / "segments_anno.json"
    for path in (mesh_path, segments_path, annotations_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    coords = read_mesh_xyz(mesh_path)
    segments = np.asarray(
        json.loads(segments_path.read_text(encoding="utf-8"))["segIndices"],
        dtype=np.int64,
    )
    groups = json.loads(
        annotations_path.read_text(encoding="utf-8")
    )["segGroups"]
    if len(coords) != len(segments):
        raise ValueError(
            f"{sid}: mesh has {len(coords)} vertices but segments has "
            f"{len(segments)} entries"
        )
    return coords, segments, groups


def build_targets(
    sid: str, raw_root: str | Path = DEFAULT_RAW_ROOT, vocab: str = "official84"
) -> dict:
    """Build the GT arrays and summary for one ScanNet++ scene."""
    names, mapping, stuff = load_taxonomy(raw_root, vocab)
    coords, segments, groups = read_scene(raw_root, sid)
    membership, objects, background_groups = segment_memberships(
        groups, names, mapping, stuff
    )
    strict, offsets, ambiguous_ids = encode_memberships(segments, membership)

    class_by_instance = np.full(len(objects) + 1, -1, dtype=np.int64)
    for item in objects:
        class_by_instance[item["instance_id"]] = item["class_id"]
    semantic = np.full(len(segments), -1, dtype=np.int64)
    labelled = strict >= 0
    semantic[labelled] = class_by_instance[strict[labelled]]

    lengths = np.diff(offsets)
    counts = Counter(
        item["class_name"] for item in objects if item["class_name"] is not None
    )
    # instance id -> class name, so an evaluator can ask "is this instance a cup?"
    # without rebuilding the annotation order itself
    instance_names = ["<background>"] * (len(objects) + 1)
    for item in objects:
        instance_names[item["instance_id"]] = str(item["class_name"])
    per_class_counts: dict[str, int] = {}
    for name in names:
        if counts.get(name):
            per_class_counts[name] = int(counts[name])
    # Keep every requested target class visible even when the class is absent
    # from the active vocabulary (e.g. phone/switch/lamp under official84).
    for name in TARGET_CLASSES:
        per_class_counts.setdefault(name, 0)
    summary = {
        "sid": sid,
        "vocab": vocab,
        "classes": list(names),
        "raw_groups": len(groups),
        "foreground_objects": len(objects),
        "background_groups": list(background_groups),
        "ambiguous_vertices": int((lengths > 1).sum()),
        "unannotated_vertices": int((lengths == 0).sum()),
        "per_class_counts": per_class_counts,
        "instance_classes": list(instance_names),
        "target_classes_present": {
            name: name in names for name in TARGET_CLASSES
        },
    }
    return {
        "sid": sid,
        "vocab": vocab,
        "coords": coords,
        "semantic": semantic,
        "instance": strict,
        "ambiguous_offsets": offsets,
        "ambiguous_ids": ambiguous_ids,
        "objects": objects,
        "summary": summary,
    }


def write_targets(result: dict, output: str | Path) -> tuple[Path, Path]:
    """Write ``<output>/<sid>.npz`` and ``<output>/<sid>.json``."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    sid = result["sid"]
    npz_path = output / f"{sid}.npz"
    json_path = output / f"{sid}.json"
    np.savez_compressed(
        npz_path,
        coords=np.asarray(result["coords"], dtype=np.float64),
        semantic=np.asarray(result["semantic"], dtype=np.int64),
        instance=np.asarray(result["instance"], dtype=np.int64),
        ambiguous_offsets=np.asarray(result["ambiguous_offsets"], dtype=np.int64),
        ambiguous_ids=np.asarray(result["ambiguous_ids"], dtype=np.int32),
    )
    json_path.write_text(
        json.dumps(result["summary"], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return npz_path, json_path


def gaussian_correspondence(
    mesh_xyz: np.ndarray,
    gaussian_xyz: np.ndarray,
    max_distance: float = 0.05,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Nearest mesh vertex for each Gaussian, never used to edit GT keys."""
    try:
        from scipy.spatial import cKDTree
    except ImportError as exc:  # pragma: no cover - environment-specific
        raise RuntimeError("Gaussian correspondence requires scipy") from exc
    tree = cKDTree(np.asarray(mesh_xyz, dtype=np.float64))
    distances, indices = tree.query(
        np.asarray(gaussian_xyz, dtype=np.float64), k=1, workers=-1
    )
    distances = np.asarray(distances, dtype=np.float64)
    indices = np.asarray(indices, dtype=np.int64)
    return indices, distances.astype(np.float32), distances <= max_distance


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--sid", required=True, help="ScanNet++ scene id")
    parser.add_argument(
        "--raw-root",
        type=Path,
        default=DEFAULT_RAW_ROOT,
        help="ScanNet++ root containing data/ and metadata/",
    )
    parser.add_argument("--vocab", choices=VOCABULARIES, default="official84")
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="directory for <sid>.npz and <sid>.json",
    )
    parser.add_argument(
        "--max-distance",
        type=float,
        default=0.05,
        help=(
            "nearest-neighbour radius for the optional --gaussian-ply "
            "correspondence sidecar; it never filters the GT npz"
        ),
    )
    parser.add_argument(
        "--gaussian-ply",
        type=Path,
        help="optional reconstructed Gaussian PLY; writes a separate "
        "<sid>.correspondence.npz",
    )
    args = parser.parse_args(argv)
    if not np.isfinite(args.max_distance) or args.max_distance < 0:
        parser.error("--max-distance must be a finite non-negative number")

    result = build_targets(args.sid, args.raw_root, args.vocab)
    npz_path, json_path = write_targets(result, args.output)
    summary = result["summary"]
    print(
        f"{args.sid}: {len(result['coords'])} vertices, "
        f"{summary['foreground_objects']} foreground objects, "
        f"{summary['ambiguous_vertices']} ambiguous, "
        f"{summary['unannotated_vertices']} unannotated"
    )
    print(f"wrote {npz_path}")
    print(f"wrote {json_path}")

    if args.gaussian_ply is not None:
        gaussian_xyz = read_mesh_xyz(args.gaussian_ply)
        nearest, distance, valid = gaussian_correspondence(
            result["coords"], gaussian_xyz, args.max_distance
        )
        sidecar = Path(args.output) / f"{args.sid}.correspondence.npz"
        np.savez_compressed(
            sidecar,
            nearest_mesh_vertex=nearest,
            distance=distance,
            valid=valid,
            max_distance=np.float64(args.max_distance),
        )
        print(
            f"wrote {sidecar} "
            f"({int(valid.sum())}/{len(valid)} within {args.max_distance} m)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

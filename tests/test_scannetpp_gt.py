"""Synthetic checks for the ScanNet++ GT builder.

These tests never touch the real dataset: they create a tiny PLY mesh, a
segments file with one segment per vertex, and overlapping segGroups.  The
overlap is the important part -- a segment shared by two groups must keep both
candidates and must not become a last-writer-wins instance.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.scannetpp_gt import TARGET_CLASSES, build_targets, main as gt_main  # noqa: E402

SID = "scene0001"

# 84 ordered benchmark classes.  The five benchmark target classes are present,
# while phone/switch/lamp deliberately stay outside this vocabulary.
OFFICIAL_CLASSES = [f"filler-{index:02d}" for index in range(84)]
for _slot, _label in zip(
    (0, 7, 14, 21, 28), ("cup", "socket", "speaker", "book", "trash can")
):
    OFFICIAL_CLASSES[_slot] = _label

# Raw ScanNet++ label list.  The order is deliberately different from the
# benchmark order so semantic indices differ even for shared labels.
RAW_CLASSES = [
    "book",
    "cup",
    "speaker",
    "phone",
    "switch",
    "lamp",
    "socket",
    "trash can",
    "chair",
    "table",
    "monitor",
]
STUFF = ["wall", "floor"]


def write_metadata(root: Path) -> None:
    metadata = root / "metadata"
    benchmark = metadata / "semantic_benchmark"
    benchmark.mkdir(parents=True, exist_ok=True)
    (benchmark / "top100_instance.txt").write_text(
        "\n".join(OFFICIAL_CLASSES) + "\n", encoding="utf-8"
    )
    rows = ["class,semantic_map_to,instance_map_to"]
    rows.extend(f"{label},," for label in RAW_CLASSES)
    (benchmark / "map_benchmark.csv").write_text(
        "\n".join(rows) + "\n", encoding="utf-8"
    )
    (metadata / "instance_classes.txt").write_text(
        "\n".join(RAW_CLASSES) + "\n", encoding="utf-8"
    )
    (metadata / "semantic_classes.txt").write_text(
        "\n".join(RAW_CLASSES + STUFF) + "\n", encoding="utf-8"
    )


def write_mesh(path: Path, xyz: np.ndarray) -> None:
    from plyfile import PlyData, PlyElement

    vertices = np.empty(len(xyz), dtype=[("x", "f4"), ("y", "f4"), ("z", "f4")])
    for axis in range(3):
        vertices[("x", "y", "z")[axis]] = xyz[:, axis]
    PlyData([PlyElement.describe(vertices, "vertex")], text=False).write(str(path))


def make_scene(root: Path, groups: list[dict]) -> Path:
    """Six vertices, six segment IDs, one segment per vertex."""
    write_metadata(root)
    scans = root / "data" / SID / "scans"
    scans.mkdir(parents=True, exist_ok=True)
    xyz = np.arange(18, dtype=np.float32).reshape(6, 3) * 0.25
    write_mesh(scans / "mesh_aligned_0.05.ply", xyz)
    (scans / "segments.json").write_text(
        json.dumps({"segIndices": [0, 1, 2, 3, 4, 5]}), encoding="utf-8"
    )
    (scans / "segments_anno.json").write_text(
        json.dumps({"segGroups": groups}), encoding="utf-8"
    )
    return root


def overlapping_scene(root: Path) -> Path:
    groups = [
        {"id": 10, "objectId": 100, "label": "cup", "segments": [0, 1, 2]},
        {"id": 11, "objectId": 101, "label": "book", "segments": [2, 3]},
        {"id": 12, "objectId": 102, "label": "wall", "segments": [4]},
    ]
    return make_scene(root, groups)


def test_shared_segment_is_ambiguous(tmp_path: Path) -> None:
    result = build_targets(SID, overlapping_scene(tmp_path), "official84")
    instance = result["instance"]
    offsets = result["ambiguous_offsets"]
    allowed = result["ambiguous_ids"]

    assert instance.tolist() == [1, 1, -1, 2, 0, -1]
    assert result["semantic"].tolist() == [0, 0, -1, 21, -1, -1]
    # Vertex 2 is in both cup (1) and book (2); both candidates survive.
    assert instance[2] == -1 and result["semantic"][2] == -1
    assert offsets.tolist() == [0, 1, 2, 4, 5, 6, 6]
    assert allowed.tolist() == [1, 1, 1, 2, 2, 0]
    assert allowed[offsets[2] : offsets[3]].tolist() == [1, 2]
    assert result["summary"]["ambiguous_vertices"] == 1
    assert np.flatnonzero(np.diff(offsets) > 1).tolist() == [2]


def test_stuff_group_is_background(tmp_path: Path) -> None:
    result = build_targets(SID, overlapping_scene(tmp_path), "official84")
    # `wall` is a stuff class: background instance 0 and void semantic label.
    assert result["instance"][4] == 0
    assert result["semantic"][4] == -1
    assert result["summary"]["background_groups"] == [12]
    # Vertex 5 belongs to no group.
    assert result["instance"][5] == -1
    assert result["semantic"][5] == -1
    assert result["summary"]["unannotated_vertices"] == 1


def test_vocabularies_change_semantic_only(tmp_path: Path) -> None:
    root = overlapping_scene(tmp_path)
    official = build_targets(SID, root, "official84")
    raw = build_targets(SID, root, "raw")

    np.testing.assert_array_equal(official["instance"], raw["instance"])
    np.testing.assert_array_equal(
        official["ambiguous_offsets"], raw["ambiguous_offsets"]
    )
    assert official["semantic"].tolist() == [0, 0, -1, 21, -1, -1]
    assert raw["semantic"].tolist() == [1, 1, -1, 0, -1, -1]
    assert not np.array_equal(official["semantic"], raw["semantic"])
    assert len(official["summary"]["classes"]) == 84
    assert len(raw["summary"]["classes"]) == len(RAW_CLASSES)

    presence = official["summary"]["target_classes_present"]
    assert presence["cup"] is True and presence["socket"] is True
    assert presence["phone"] is False
    assert presence["switch"] is False
    assert presence["lamp"] is False
    # Missing target classes still have an explicit zero count.
    assert official["summary"]["per_class_counts"]["phone"] == 0
    assert raw["summary"]["target_classes_present"] == {
        name: True for name in TARGET_CLASSES
    }


def test_out_of_vocab_label_is_strict_instance_but_void(tmp_path: Path) -> None:
    groups = [{"id": 20, "objectId": 200, "label": "phone", "segments": list(range(6))}]
    root = make_scene(tmp_path, groups)
    official = build_targets(SID, root, "official84")
    raw = build_targets(SID, root, "raw")

    # `phone` is not one of the 84 benchmark classes: keep the instance slot,
    # but its semantic label is void.
    assert official["instance"].tolist() == [1] * 6
    assert official["semantic"].tolist() == [-1] * 6
    assert official["summary"]["per_class_counts"]["phone"] == 0
    # The raw vocabulary knows the label.
    assert raw["semantic"].tolist() == [3] * 6


def test_cli_writes_consumer_keys_and_summary(tmp_path: Path) -> None:
    root = overlapping_scene(tmp_path)
    output = tmp_path / "out"
    code = gt_main(
        [
            "--sid",
            SID,
            "--raw-root",
            str(root),
            "--vocab",
            "official84",
            "--output",
            str(output),
        ]
    )
    assert code == 0
    npz_path = output / f"{SID}.npz"
    json_path = output / f"{SID}.json"
    assert npz_path.is_file() and json_path.is_file()

    payload = np.load(npz_path)
    assert set(payload.files) == {
        "coords",
        "semantic",
        "instance",
        "ambiguous_offsets",
        "ambiguous_ids",
    }
    assert payload["coords"].shape == (6, 3)
    assert payload["semantic"].dtype == np.int64
    assert payload["instance"].dtype == np.int64
    assert payload["ambiguous_offsets"].dtype == np.int64
    assert payload["ambiguous_ids"].dtype == np.int32
    np.testing.assert_allclose(
        payload["coords"], np.arange(18, dtype=np.float32).reshape(6, 3) * 0.25
    )

    summary = json.loads(json_path.read_text(encoding="utf-8"))
    assert set(summary) == {
        "sid",
        "vocab",
        "classes",
        "raw_groups",
        "foreground_objects",
        "background_groups",
        "ambiguous_vertices",
        "unannotated_vertices",
        "per_class_counts",
        "target_classes_present",
        "instance_classes",
    }
    # the evaluator needs to turn a predicted-vs-GT instance id back into a class name
    assert len(summary["instance_classes"]) == summary["foreground_objects"] + 1
    assert summary["instance_classes"][0] == "<background>"
    assert set(summary["instance_classes"][1:]) <= set(summary["classes"])
    assert summary["sid"] == SID and summary["vocab"] == "official84"
    assert summary["raw_groups"] == 3
    assert summary["foreground_objects"] == 2


def test_max_distance_does_not_touch_gt_npz(tmp_path: Path) -> None:
    root = overlapping_scene(tmp_path)
    first = tmp_path / "first"
    second = tmp_path / "second"
    base = [
        "--sid",
        SID,
        "--raw-root",
        str(root),
        "--vocab",
        "official84",
    ]
    assert gt_main([*base, "--output", str(first), "--max-distance", "0"]) == 0
    assert gt_main([*base, "--output", str(second), "--max-distance", "5"]) == 0
    left = np.load(first / f"{SID}.npz")
    right = np.load(second / f"{SID}.npz")
    assert set(left.files) == set(right.files)
    for key in left.files:
        np.testing.assert_array_equal(left[key], right[key])


def _run_tests() -> int:
    import tempfile

    tests = [
        value
        for name, value in sorted(globals().items())
        if name.startswith("test_")
    ]
    for test in tests:
        if test.__code__.co_argcount == 1:
            with tempfile.TemporaryDirectory() as directory:
                test(Path(directory))
        else:
            test()
        print(f"ok {test.__name__}")
    print(f"{len(tests)} checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(_run_tests())

import json
from pathlib import Path

import numpy as np
import pytest

from category_priors.category_knowledge.calibration import prepare_calibration, projected_owner_labels
from category_priors.category_knowledge.samples import load_calibration_samples
from category_priors.category_knowledge.types import KnowledgeGraph


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def frozen_fixture(tmp_path):
    root = tmp_path / "frozen"
    sid, camera, frame = "scene0191_00", "scene0191_00:frame-000000", "frame-000000"
    sources = ["target001", "target002"]
    objects = [{"uid": uid, "views": [{"camera_uid": camera, "image_name": frame, "role": "construction"}]} for uid in sources]
    write_json(root / "场景" / sid / "目标.json", {"gaussian_count": 5, "objects": objects})
    write_json(root / "场景/scene0119_00/目标.json", {"gaussian_count": 1, "objects": []})
    fixed = [{"scene_id": sid, "uid": uid, "status": "matched", "instance_id": 5,
              "object_id": sid + ":official_instance:5"} for uid in sources]
    write_json(root / "评价/固定目标对应.json", {"observation_fingerprint": "frozen-id", "objects": fixed})
    records = [{"scene_id": sid, "uid": uid, "camera_uid": camera, "object_id": sid + ":official_instance:5",
                "tp": 1, "fp": 1, "fn": 1, "tn": 1} for uid in sources]
    write_json(root / "拟合/观察计数.json", {"records": records, "skipped": []})
    review = tmp_path / "review.json"
    write_json(review, {"observation_fingerprint": "frozen-id", "exclusions": []})
    folder = root / "场景" / sid / "观察" / sources[0] / frame
    write_json(folder / "observation.json", {"status": "complete", "camera_uid": camera})
    np.savez(folder / "prediction.npz", sam=np.array([[1, 0, 1], [1, 0, 0]], bool),
             actual_observed_pixels=np.ones((2, 3), bool), occlusion_unknown_pixels=np.zeros((2, 3), bool))
    np.savez(folder / "mass.npz", positive=np.array([.8, .3, .2, 0, .2]), visible=np.array([1, 1, 1, .1, .5]))
    contribution = root / "场景" / sid / "贡献"
    contribution.mkdir()
    np.savez(contribution / (frame + ".npz"), ids=np.array([[0, 0, 1], [2, 3, -1]]),
             maximum=np.ones((2, 3)), opacity=np.ones((2, 3)))
    baseline = root / "场景" / sid / "结果/可见性汇总"
    baseline.mkdir(parents=True)
    np.savez(baseline / (sources[0] + ".npz"), local_selected=np.array([0, 3]))
    annotation = {"known": np.array([[1, 1, 1], [0, 0, 1]], bool),
                  "instance_ids": np.array([[5, 5, 9], [5, 0, 9]]), "instance_member": "0.png",
                  "semantic_member": "0.png", "boundary_pixels": 2}
    calls = []
    def loader(scene, image, size, **kwargs):
        calls.append((scene, image, size))
        return annotation
    return root, review, loader, calls


def test_dominant_mapping_never_turns_unknown_or_mixed_pixels_into_external():
    ids = np.array([[0, 0, 1, 2, 3]])
    instance = np.array([[5, 9, 9, 0, 5]])
    known = np.array([[1, 1, 1, 0, 1]], bool)
    labels, counts = projected_owner_labels(ids, np.ones_like(ids), np.ones_like(ids), np.ones_like(known),
                                            known, instance, 5, 5,
                                            occlusion_unknown=np.array([[0, 0, 0, 0, 1]], bool))
    assert labels.tolist() == [-1, 1, -1, -1, -1]
    assert counts["dominant_pixels"].tolist() == [2, 1, 1, 1, 0]


def test_prepare_reads_only_reviewed_training_sources_and_preserves_weak_label_scope(tmp_path):
    root, review, loader, calls = frozen_fixture(tmp_path)
    source_before = (root / "拟合/观察计数.json").read_bytes()
    manifest_path = prepare_calibration(root, tmp_path / "prepared", review_path=review, annotation_loader=loader)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["accepted_source_observations"] == 2
    assert manifest["unique_physical_cameras"] == 1
    assert manifest["physical_objects"] == 1
    assert not manifest["labels_are_3d_ground_truth"] and not manifest["reads_evaluation_annotations"]
    assert calls == [("scene0191_00", "frame-000000", (3, 2))]
    assert manifest["duplicate_sources"][0]["selected_source_uid"] == "target001"
    entry = manifest["samples"][0]
    with np.load(manifest_path.parent / entry["npz"], allow_pickle=False) as arrays:
        assert arrays["known_owner"].tolist() == [0, 1, -1, -1, -1]
        assert np.all(arrays["observations"][:, [1, 7]] == 0)
        np.testing.assert_allclose(arrays["observations"][:, 0], [.8, .3, .2, 0, .4])
    reference = KnowledgeGraph("ref", "concept", "whole", ["part"], np.zeros((1, 448)), np.zeros((1, 12)))
    samples = load_calibration_samples(manifest_path, reference)
    assert samples[0].metadata["supervision"] == "owner_only"
    assert "weak_owner" in samples[0].regions.metadata["point_domain"]
    assert samples[0].correspondence_sets == [None] * 5
    assert source_before == (root / "拟合/观察计数.json").read_bytes()


def test_mismatched_review_or_changed_pixel_counts_fail_closed(tmp_path):
    root, review, loader, _ = frozen_fixture(tmp_path)
    write_json(review, {"observation_fingerprint": "different", "exclusions": []})
    with pytest.raises(ValueError, match="different observations"):
        prepare_calibration(root, tmp_path / "prepared", review_path=review, annotation_loader=loader)
    write_json(review, {"observation_fingerprint": "frozen-id", "exclusions": []})
    record_path = root / "拟合/观察计数.json"
    records = json.loads(record_path.read_text())
    records["records"][0]["tp"] = 99
    write_json(record_path, records)
    with pytest.raises(ValueError, match="pixel counts"):
        prepare_calibration(root, tmp_path / "prepared", review_path=review, annotation_loader=loader)

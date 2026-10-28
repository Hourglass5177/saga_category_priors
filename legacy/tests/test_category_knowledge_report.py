import base64
import json
import re

import numpy as np
import pytest

from category_priors.category_knowledge.evaluation import (
    evaluate_paired_scene_instances, evaluate_scene_instances, pixel_metrics,
)
from category_priors.category_knowledge.integration import match_to_decision
from category_priors.category_knowledge.report import write_object_report
from category_priors.category_knowledge.types import MatchResult, RegionGraph, TargetState


def fixture():
    uid = "scope </script><script>alert(1)</script>"
    target = TargetState(uid, "scene", "lampshade", np.array([0, 4]))
    graph = RegionGraph(uid, np.array([7, 0, 4]), np.array([[0, 0, 1], [0, 0, 0], [1, 0, 0]]),
        np.ones((3, 448)), np.array([0, 1, 2]), np.ones((3, 448)), np.zeros((3, 12)), np.zeros((3, 8)))
    match = MatchResult(uid, ["target", "unknown", "external"], [1, None, None],
                        reference_uid="reference", status="complete",
                        diagnostics={"reference_part_names": ["body", "shade"]})
    return target, graph, match, match_to_decision(target, graph, match)


def read_data(html):
    return json.loads(re.search(r'<script id="report-data" type="application/json">(.*?)</script>', html, re.S).group(1))


def test_standalone_report_preserves_original_ids_real_preview_and_separate_evaluation_scopes(tmp_path):
    preview = tmp_path / "actual-preview.png"
    preview.write_bytes(base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="))
    metrics = {"object": {"delta_iou": -.1}, "scene": {"mean_matched_iou": .42}}
    target, graph, match, decision = fixture()
    output = write_object_report(tmp_path / "report", target, graph, match, decision,
                                 metrics=metrics, views=[{"path": preview, "label": "supplied RGB", "camera_uid": "heldout"}])
    html = output.read_text(encoding="utf-8")
    data = read_data(html)
    assert data["original_ids"] == [7, 0, 4]
    assert data["initial_g2"] == [False, True, True]
    assert data["final_membership"] == [True, True, False]
    assert data["matched_parts"] == [1, None, None]
    assert data["reference_part_names"] == ["body", "shade"]
    assert data["object_metrics"] == metrics["object"] and data["scene_metrics"] == metrics["scene"]
    assert data["views"][0]["image"] == "data:image/png;base64," + base64.b64encode(preview.read_bytes()).decode()
    assert '<script src=' not in html and 'https://' not in html
    assert '</script><script>alert(1)</script>' not in html
    assert data["target_uid"] == target.target_uid
    assert html.count('<canvas ') == 3


def test_report_does_not_fabricate_missing_views_or_hide_unrepresented_members(tmp_path):
    target, graph, match, decision = fixture()
    target.initial_g2_ids = np.array([0, 4, 11])
    output = write_object_report(tmp_path, target, graph, match, decision)
    data = read_data(output.read_text(encoding="utf-8"))
    assert data["views"] == []
    assert data["omitted_initial_count"] == data["omitted_final_count"] == 1
    with pytest.raises(FileNotFoundError):
        write_object_report(tmp_path, target, graph, match, decision, views=[tmp_path / "missing.png"])


def test_pixel_metrics_ignore_unknown_predictions_and_do_not_rescale_or_threshold():
    prediction = np.array([[1, 1, 1], [0, 0, 1]])
    truth = np.array([[1, 0, 0], [1, 0, 1]])
    known = np.array([[1, 1, 0], [1, 1, 0]])
    report = pixel_metrics(prediction, truth, known)
    assert [report[key] for key in ("tp", "fp", "fn", "tn")] == [1, 1, 1, 1]
    assert report["iou"] == 1 / 3
    assert report["prediction_unknown_pixels"] == 2 and report["known_pixels"] == 4
    empty = pixel_metrics(prediction, truth, np.zeros_like(known))
    assert empty["iou"] is empty["recall"] is empty["precision"] is None
    with pytest.raises(ValueError, match="identical"):
        pixel_metrics(prediction, truth[:, :2], known)
    with pytest.raises(ValueError, match="0/1"):
        pixel_metrics(prediction * .2, truth, known)


def payload(labels, names):
    return {"point_labels": labels, "instances": {
        str(i): {"class": "unknown", "score": .5, "object_uid": name} for i, name in enumerate(names)}}


def test_scene_bridge_uses_existing_one_to_one_metric_with_unknown_classes_and_point_mapping():
    prediction = payload([0, 0, 1, 1, 1], ["a", "b"])
    original = json.dumps(prediction)
    truth = np.array([0, 1, 1, 2, 2, -1])
    report = evaluate_scene_instances(prediction, truth, scene_id="scene",
                                      point_indices=np.array([-1, 0, 1, 2, 3, 4]))
    assert report["mean_matched_iou"] == 1
    assert report["thresholds"]["0.5"]["true_positive"] == 2
    assert report["unknown_class_prediction_instances"] == report["unknown_class_gt_instances"] == 2
    assert report["ignored_points"] == 1 and report["valid_points"] == 5
    assert report["prediction_identities"][0] == {"prediction_id": 1, "export_id": 0, "object_uid": "a", "class": "unknown"}
    assert json.dumps(prediction) == original
    with pytest.raises(ValueError, match="explicit"):
        evaluate_scene_instances(prediction, truth)


def test_scene_pairing_keeps_scene_and_object_metrics_distinct_and_preserves_false_positives():
    before = payload([0, 0, 0, 0, 0], ["merged"])
    after = payload([0, 0, 1, 1, 2], ["a", "b", "false_positive"])
    truth = np.array([1, 1, 2, 2, 0])
    report = evaluate_paired_scene_instances(before, after, truth, scene_id="scene")
    assert report["updated"]["mean_matched_iou"] == 1
    assert report["updated"]["thresholds"]["0.5"]["false_positive"] == 1
    assert report["rescued"] == 2  # old merged mask has IoU 2/5 < .5 for either GT
    assert report["delta_mean_iou"] > 0
    assert report["updated"]["evaluation_scope"] == "full_scene_instances"
    masked = evaluate_scene_instances(after, truth, known=[1, 1, 1, 1, 0])
    assert masked["thresholds"]["0.5"]["false_positive"] == 0
    assert masked["ignored_only_prediction_instances"] == 1
    json.dumps(report, allow_nan=False)

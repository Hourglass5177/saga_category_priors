from tools.clip_verify import verify_scene


def test_rule_drops_rejected_and_scales_accepted():
    classes = ["cup", "book", "object"]
    output = {"point_labels": [0, 0, 1, 1, 2, -1],
              "instances": {"0": {"class": "cup", "score": 0.15},
                            "1": {"class": "book", "score": 0.12},
                            "2": {"class": "cup", "score": 0.9}}}
    rows = [{"instance": 0, "classes": classes, "probs": [0.05, 0.9, 0.05]},   # rejected
            {"instance": 1, "classes": classes, "probs": [0.3, 0.6, 0.1]}]     # agrees
    result, records = verify_scene(output, rows, 0.1)
    assert result["point_labels"] == [-1, -1, 1, 1, 2, -1]
    assert set(result["instances"]) == {"1", "2"}
    assert result["instances"]["1"]["score"] == 0.12
    assert result["instances"]["2"]["score"] == 0.9
    assert [r["action"] for r in records] == ["drop", "scale"]


def test_rule_scales_disagreeing_but_plausible():
    classes = ["cup", "book", "object"]
    output = {"point_labels": [0], "instances": {"0": {"class": "cup", "score": 0.1}}}
    rows = [{"instance": 0, "classes": classes, "probs": [0.3, 0.6, 0.1]}]
    result, records = verify_scene(output, rows, 0.1)
    assert abs(result["instances"]["0"]["score"] - 0.05) < 1e-9
    assert records[0]["action"] == "scale"

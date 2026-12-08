import numpy as np

from tools.merge_candidates import APPEND_HIGH, merge_scene


def _output():
    """10 Gaussians: 0-5 a 'table' instance (score 0.6), 6-9 background."""
    labels = [0] * 6 + [-1] * 4
    return {"point_labels": labels, "is_big_gaussian": [False] * 10,
            "is_transparent_gaissian": [False] * 10,
            "instances": {"0": {"class": "table", "score": 0.6, "bbox": [0.0] * 24}}}


def _xyz():
    return np.random.default_rng(0).uniform(0, 1, size=(10, 3)).astype(np.float32)


def _cand(members, cls="cup", vote=0.9, keep=True):
    return {"class": cls, "members": np.asarray(members), "mean_vote": vote,
            "observed_frac": 1.0, "prior_keep": keep, "prior_excess": 0.0}


def _merge(cands, **kw):
    opts = dict(gate="prior", take="background", score_rule="s1", rank="append",
                dedup_iou=0.5, min_points=2, channel={"cup", "book"})
    opts.update(kw)
    return merge_scene(_output(), _xyz(), cands, **opts)


def test_append_ranks_below_existing_and_takes_background_only():
    merged, records = _merge([_cand([4, 5, 6, 7, 8])])
    labels = np.asarray(merged["point_labels"])
    assert records[0]["result"] == "added" and records[0]["points"] == 3
    new = [k for k, v in merged["instances"].items() if v["class"] == "cup"][0]
    assert set(np.flatnonzero(labels == int(new))) == {6, 7, 8}
    assert merged["instances"][new]["score"] < APPEND_HIGH <= 0.6
    assert (labels[:6] == labels[0]).all()  # table untouched


def test_host_mode_takes_from_non_channel_host_but_gate_and_dedup_apply():
    merged, records = _merge([_cand([4, 5, 6, 7])], take="host")
    labels = np.asarray(merged["point_labels"])
    new = [k for k, v in merged["instances"].items() if v["class"] == "cup"][0]
    assert set(np.flatnonzero(labels == int(new))) == {4, 5, 6, 7}
    _, records = _merge([_cand([0, 1, 2, 3, 4, 5])])
    assert records[0]["result"] == "duplicate"
    _, records = _merge([_cand([6, 7, 8], keep=False)])
    assert records == []
    _, records = _merge([_cand([6, 7, 8], keep=False)], gate="none")
    assert records[0]["result"] == "added"


def test_later_candidates_do_not_steal_from_earlier_ones():
    merged, records = _merge([_cand([6, 7, 8], vote=0.9), _cand([8, 9], cls="book", vote=0.5)],
                             take="host")
    results = [r["result"] for r in records]
    assert results[0] == "added" and results[1] == "too_few"

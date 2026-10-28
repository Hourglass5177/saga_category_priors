"""The relation-label cap must preserve the original labels and RNG stream."""
import tracemalloc

import numpy as np
import pytest

from category_priors.category_knowledge.samples import _sample_relation_labels
from category_priors.category_knowledge.types import RelationEdge


class RecordingRNG:
    def __init__(self, seed):
        self.generator = np.random.default_rng(seed)
        self.calls = []

    def integers(self, high):
        self.calls.append(("integers", high))
        return self.generator.integers(high)

    def choice(self, count, size, replace):
        self.calls.append(("choice", count, size, replace))
        return self.generator.choice(count, size, replace=replace)


def original_relation_labels(edges, owners, truth_parts, candidates, reference_count, rng, cap):
    # The original production loop is the oracle, including its random draws.
    labels = []
    for edge in edges:
        i, k = edge.source, edge.target
        if owners[i] == 2 or owners[k] == 2 or len(truth_parts[i]) != 1 or len(truth_parts[k]) != 1:
            continue
        left, right = set(candidates[i]), set(candidates[k])
        left.add(int(rng.integers(reference_count)))
        right.add(int(rng.integers(reference_count)))
        for j in sorted(left):
            for l in sorted(right):
                same_source_part = truth_parts[i] == truth_parts[k]
                compatible = (owners[i] == owners[k] == 0 and j in candidates[i]
                              and l in candidates[k] and ((j == l) == same_source_part))
                labels.append((i, k, j, l, int(compatible)))
    if len(labels) > cap:
        selected = rng.choice(len(labels), cap, replace=False)
        labels = [labels[int(i)] for i in sorted(selected)]
    return labels


def relation_case(kind):
    truth = [{("query", 0)}, {("query", 0)}, {("query", 1)}, {("foreign", 0)},
             {("query", 1), ("foreign", 0)}, {("query", 0), ("query", 1)}, {("query", 2)}]
    owners = [0, 0, 0, 1, 2, 0, 0]
    candidates = [{0, 2, 4}, {0, 2, 4}, {1, 3}, {0, 2, 4}, {0, 1}, {0, 1}, set()]
    reference_count = 7
    # Non-sorted edges also guard preservation of block order.
    pairs = [(2, 3), (0, 1), (1, 4), (0, 2), (2, 5), (3, 6), (1, 2), (0, 6)]
    if kind == "repeated":
        reference_count = 87
        candidates[:4] = [set(range(86)) for _ in range(4)]
    elif kind == "exact":
        candidates = [{0}, {0}, {1}, {0}, {0, 1}, {0, 1}, {2}]
    elif kind == "skipped":
        pairs = [(0, 4), (2, 5)]
    elif kind == "empty":
        pairs = []
    return [RelationEdge(i, k, "geometric_adjacency") for i, k in pairs], owners, truth, candidates, reference_count


@pytest.mark.parametrize("kind", ["mixed", "repeated", "exact", "skipped", "empty"])
@pytest.mark.parametrize("seed", [0, 1, 7, 42, 99])
@pytest.mark.parametrize("budget", [0, 1, 256, "equal", "all"])
def test_relation_labels_and_rng_match_original(kind, seed, budget):
    args = relation_case(kind)
    if isinstance(budget, str):
        total = len(original_relation_labels(*args, RecordingRNG(seed), 10**9))
        cap = total + int(budget == "all")
    else:
        cap = budget
    original_rng, optimized_rng = RecordingRNG(seed), RecordingRNG(seed)
    expected = original_relation_labels(*args, original_rng, cap)
    actual = _sample_relation_labels(*args, optimized_rng, cap)
    assert actual == expected
    assert optimized_rng.calls == original_rng.calls
    assert optimized_rng.generator.bit_generator.state == original_rng.generator.bit_generator.state
    np.testing.assert_array_equal(optimized_rng.generator.random(20), original_rng.generator.random(20))
    np.testing.assert_array_equal(optimized_rng.generator.integers(2**31, size=20),
                                  original_rng.generator.integers(2**31, size=20))


def test_relation_cap_bounds_cartesian_label_allocation():
    # 160,000 candidates fit the original fixture in memory, but must not all
    # become Python tuples when the requested supervision contains 256 rows.
    candidates = [set(range(400)), set(range(400))]
    tracemalloc.start()
    try:
        labels = _sample_relation_labels([RelationEdge(0, 1, "geometric_adjacency")], [0, 0],
                                         [{("query", 0)}, {("query", 1)}], candidates,
                                         400, RecordingRNG(7), 256)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert len(labels) == 256
    assert peak < 2 * 1024**2

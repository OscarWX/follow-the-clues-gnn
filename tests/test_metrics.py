import pytest

from clues.metrics import evaluate, hit_at_k, reciprocal_rank


def test_hit_at_k_is_recall_over_all_gold():
    assert hit_at_k([5, 1, 9], {1, 7}, 1) == 0.0
    assert hit_at_k([5, 1, 9], {1, 7}, 2) == 0.5
    assert hit_at_k([], {1}, 5) == 0.0


def test_reciprocal_rank():
    assert reciprocal_rank([3, 4, 1], {1}) == pytest.approx(1 / 3)
    assert reciprocal_rank([3, 4], {1}) == 0.0


def test_evaluate_averages_over_issues():
    res = evaluate([[1, 2], [3, 4]], [{1}, {4}], ks=(1, 2))
    assert res["hit@1"] == 0.5
    assert res["hit@2"] == 1.0
    assert res["mrr"] == pytest.approx(0.75)
    assert res["n"] == 2

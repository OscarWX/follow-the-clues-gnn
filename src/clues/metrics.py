"""Ranking metrics, matching GREPO's evaluation protocol.

GREPO's "Hit@K" is per-issue recall at K, averaged over issues:
|gold ∩ top-K| / |gold|, where |gold| counts every changed function, including
any that never made it into the candidate set.
"""

from __future__ import annotations

from typing import Iterable, Sequence

KS = (1, 5, 10, 20)


def hit_at_k(ranked: Sequence[int], gold: Iterable[int], k: int) -> float:
    gold = set(gold)
    if not gold or k <= 0:
        return 0.0
    return len(set(ranked[:k]) & gold) / len(gold)


def reciprocal_rank(ranked: Sequence[int], gold: Iterable[int]) -> float:
    gold = set(gold)
    for i, node in enumerate(ranked, start=1):
        if node in gold:
            return 1.0 / i
    return 0.0


def evaluate(rankings: Sequence[Sequence[int]], golds: Sequence[Iterable[int]], ks: Sequence[int] = KS) -> dict[str, float]:
    """Average Hit@K and MRR over issues. ``rankings[i]`` is issue i's node ids, best first."""
    if len(rankings) != len(golds):
        raise ValueError("rankings and golds must have the same length")
    n = len(rankings)
    if n == 0:
        return {**{f"hit@{k}": 0.0 for k in ks}, "mrr": 0.0, "n": 0}
    golds = [set(g) for g in golds]
    out = {f"hit@{k}": sum(hit_at_k(r, g, k) for r, g in zip(rankings, golds)) / n for k in ks}
    out["mrr"] = sum(reciprocal_rank(r, g) for r, g in zip(rankings, golds)) / n
    out["n"] = n
    return out

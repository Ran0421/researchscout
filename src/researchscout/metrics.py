"""Ranking metrics with graded relevance (0 = not relevant, 1 = relevant, 2 = highly relevant).

Unjudged documents are treated as non-relevant, the standard convention when qrels
come from pooling. See the README for the bias this introduces.
"""
from __future__ import annotations

import math
import random
from typing import Mapping, Sequence


def dcg(gains: Sequence[float], k: int) -> float:
    return sum((2**g - 1) / math.log2(i + 2) for i, g in enumerate(gains[:k]))


def ndcg_at_k(ranked: Sequence[str], qrels: Mapping[str, int], k: int = 10) -> float:
    gains = [qrels.get(pid, 0) for pid in ranked]
    ideal = sorted(qrels.values(), reverse=True)
    denom = dcg(ideal, k)
    return dcg(gains, k) / denom if denom > 0 else 0.0


def precision_at_k(ranked: Sequence[str], qrels: Mapping[str, int], k: int = 5) -> float:
    if k <= 0:
        return 0.0
    return sum(qrels.get(pid, 0) >= 1 for pid in ranked[:k]) / k


def recall_at_k(ranked: Sequence[str], qrels: Mapping[str, int], k: int = 20) -> float:
    rel = {pid for pid, g in qrels.items() if g >= 1}
    if not rel:
        return 0.0
    return len(rel & set(ranked[:k])) / len(rel)


def mrr(ranked: Sequence[str], qrels: Mapping[str, int]) -> float:
    for i, pid in enumerate(ranked, start=1):
        if qrels.get(pid, 0) >= 1:
            return 1.0 / i
    return 0.0


def judged_fraction(ranked: Sequence[str], qrels: Mapping[str, int], k: int = 10) -> float:
    """Share of the top-k that has a human judgment (low values = unreliable metric)."""
    top = ranked[:k]
    return sum(pid in qrels for pid in top) / len(top) if top else 0.0


def paired_bootstrap(a: Sequence[float], b: Sequence[float], n: int = 10000, seed: int = 0):
    """Paired bootstrap over queries for mean(b) - mean(a).

    Returns (mean_diff, ci_low, ci_high, p_two_sided) with a 95% percentile CI.
    """
    assert len(a) == len(b) and len(a) > 0
    rng = random.Random(seed)
    diffs = [y - x for x, y in zip(a, b)]
    m = len(diffs)
    means = sorted(sum(diffs[rng.randrange(m)] for _ in range(m)) / m for _ in range(n))
    mean = sum(diffs) / m
    lo, hi = means[int(0.025 * n)], means[int(0.975 * n) - 1]
    below = sum(x <= 0 for x in means) / n
    above = sum(x >= 0 for x in means) / n
    return mean, lo, hi, min(1.0, 2 * min(below, above))

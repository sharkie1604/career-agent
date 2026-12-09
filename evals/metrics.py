"""Pure Information Retrieval (IR) and labeler agreement metrics."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from uuid import UUID


def recall_at_k(
    ranked_ids: Sequence[UUID],
    relevance_map: Mapping[UUID, int],
    k: int,
    min_grade: int = 2,
) -> float:
    """Compute Recall@k over items with `grade >= min_grade`.

    Returns `0.0` when `k <= 0` or when no items in `relevance_map` meet `min_grade`.
    """
    if k <= 0:
        return 0.0
    relevant = {jid for jid, grade in relevance_map.items() if grade >= min_grade}
    if not relevant:
        return 0.0
    hits = sum(1 for jid in ranked_ids[:k] if jid in relevant)
    return hits / len(relevant)


def precision_at_k(
    ranked_ids: Sequence[UUID],
    relevance_map: Mapping[UUID, int],
    k: int,
    min_grade: int = 2,
) -> float:
    """Compute Precision@k (`hits / k`) over items with `grade >= min_grade`."""
    if k <= 0:
        return 0.0
    top_k = ranked_ids[:k]
    if not top_k:
        return 0.0
    hits = sum(1 for jid in top_k if relevance_map.get(jid, 0) >= min_grade)
    return hits / k


def mrr_at_k(
    ranked_ids: Sequence[UUID],
    relevance_map: Mapping[UUID, int],
    k: int = 10,
    min_grade: int = 2,
) -> float:
    """Compute Mean Reciprocal Rank (MRR@k) for the first item with `grade >= min_grade`."""
    if k <= 0:
        return 0.0
    for idx, jid in enumerate(ranked_ids[:k], start=1):
        if relevance_map.get(jid, 0) >= min_grade:
            return 1.0 / idx
    return 0.0


def ndcg_at_k(
    ranked_ids: Sequence[UUID],
    relevance_map: Mapping[UUID, int],
    k: int = 10,
) -> float:
    """Compute normalized Discounted Cumulative Gain (nDCG@k) for graded 0..3 labels.

    Uses exponential gain `(2**grade - 1) / log2(rank + 1)` so higher grades (3 vs 2)
    and earlier ranks receive strictly greater credit.
    """
    if k <= 0:
        return 0.0

    ideal_grades = sorted((g for g in relevance_map.values() if g > 0), reverse=True)[:k]
    if not ideal_grades:
        return 0.0

    idcg = sum(
        ((2**grade) - 1) / math.log2(rank + 1)
        for rank, grade in enumerate(ideal_grades, start=1)
    )
    if idcg <= 0.0:
        return 0.0

    dcg = 0.0
    for rank, jid in enumerate(ranked_ids[:k], start=1):
        grade = relevance_map.get(jid, 0)
        if grade > 0:
            dcg += ((2**grade) - 1) / math.log2(rank + 1)

    return float(min(1.0, dcg / idcg))


def percentile(values: Sequence[float], p: float) -> float:
    """Compute the p-th percentile (`0 <= p <= 100`) using linear interpolation."""
    if not 0.0 <= p <= 100.0:
        raise ValueError(f"Percentile p must be in [0, 100], got {p}")
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (p / 100.0) * (len(ordered) - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    frac = rank - lo
    return ordered[lo] + frac * (ordered[hi] - ordered[lo])


def labeler_agreement(
    human_grades: Sequence[int],
    llm_grades: Sequence[int],
    *,
    num_grades: int = 4,
) -> dict[str, float]:
    """Compute exact agreement, within-1 agreement, and quadratic weighted Cohen's kappa."""
    if len(human_grades) != len(llm_grades):
        raise ValueError("human_grades and llm_grades must have the same length")
    n = len(human_grades)
    if n == 0:
        return {
            "count": 0.0,
            "exact_agreement": 0.0,
            "within_one_agreement": 0.0,
            "cohen_kappa": 0.0,
        }

    for g in (*human_grades, *llm_grades):
        if not 0 <= g < num_grades:
            raise ValueError(f"Grade {g} out of valid range [0, {num_grades - 1}]")

    exact = sum(1 for h, llm_g in zip(human_grades, llm_grades, strict=True) if h == llm_g)
    within_one = sum(
        1 for h, llm_g in zip(human_grades, llm_grades, strict=True) if abs(h - llm_g) <= 1
    )

    denom_sq = float((num_grades - 1) ** 2)
    observed_err = (
        sum(
            ((h - llm_g) ** 2) / denom_sq
            for h, llm_g in zip(human_grades, llm_grades, strict=True)
        )
        / n
    )

    hist_h = [0] * num_grades
    hist_l = [0] * num_grades
    for h, llm_g in zip(human_grades, llm_grades, strict=True):
        hist_h[h] += 1
        hist_l[llm_g] += 1

    expected_err = 0.0
    for i in range(num_grades):
        for j in range(num_grades):
            weight = ((i - j) ** 2) / denom_sq
            expected_err += weight * (hist_h[i] / n) * (hist_l[j] / n)

    if expected_err <= 0.0:
        kappa = 1.0 if observed_err == 0.0 else 0.0
    else:
        kappa = 1.0 - (observed_err / expected_err)

    return {
        "count": float(n),
        "exact_agreement": exact / n,
        "within_one_agreement": within_one / n,
        "cohen_kappa": kappa,
    }

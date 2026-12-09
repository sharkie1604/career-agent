"""Unit tests for pure IR metrics and labeler agreement calculations."""

import math
from uuid import UUID

import pytest

from evals.metrics import (
    labeler_agreement,
    mrr_at_k,
    ndcg_at_k,
    percentile,
    precision_at_k,
    recall_at_k,
)

J1 = UUID("00000000-0000-0000-0000-000000000001")
J2 = UUID("00000000-0000-0000-0000-000000000002")
J3 = UUID("00000000-0000-0000-0000-000000000003")
J4 = UUID("00000000-0000-0000-0000-000000000004")


def test_recall_precision_and_mrr_at_k() -> None:
    """Verify exact Recall@k, Precision@k, and MRR@k math with min_grade=2."""
    rel = {J1: 3, J2: 2, J3: 1, J4: 0}
    ranked = [J4, J3, J2, J1]

    # Only J1 (3) and J2 (2) satisfy min_grade=2.
    assert recall_at_k(ranked, rel, k=2) == 0.0
    assert math.isclose(recall_at_k(ranked, rel, k=3), 0.5)
    assert math.isclose(recall_at_k(ranked, rel, k=4), 1.0)

    assert math.isclose(precision_at_k(ranked, rel, k=4), 0.5)
    assert math.isclose(precision_at_k(ranked, rel, k=5), 2.0 / 5.0)
    assert precision_at_k([], rel, k=5) == 0.0

    # First relevant (>=2) is J2 at rank 3 -> MRR = 1/3
    assert math.isclose(mrr_at_k(ranked, rel, k=10), 1.0 / 3.0)
    assert mrr_at_k(ranked, rel, k=2) == 0.0


def test_ndcg_at_k_perfect_zero_and_graded_ordering() -> None:
    """Verify nDCG@k equals 1.0 for ideal ranking, 0.0 for none, and favors grade 3 > 2."""
    rel = {J1: 3, J2: 2, J3: 1, J4: 0}

    assert math.isclose(ndcg_at_k([J1, J2, J3, J4], rel, k=10), 1.0, rel_tol=1e-12)
    assert ndcg_at_k([J1, J2], {J1: 0, J2: 0}, k=10) == 0.0
    assert ndcg_at_k([J1, J2], {}, k=10) == 0.0

    swapped = ndcg_at_k([J2, J1, J3, J4], rel, k=10)
    assert 0.0 < swapped < 1.0

    # Exact hand-calculated DCG / IDCG for [J2(2), J1(3)] vs ideal [J1(3), J2(2)]
    dcg = (2**2 - 1) / math.log2(2) + (2**3 - 1) / math.log2(3)
    idcg = (2**3 - 1) / math.log2(2) + (2**2 - 1) / math.log2(3)
    assert math.isclose(ndcg_at_k([J2, J1], {J1: 3, J2: 2}, k=2), dcg / idcg, rel_tol=1e-12)


def test_percentile_p50_and_p95() -> None:
    """Verify percentile linear interpolation and bounds validation."""
    values = [10.0, 20.0, 30.0, 40.0, 50.0]
    assert math.isclose(percentile(values, 50.0), 30.0)
    assert math.isclose(percentile(values, 95.0), 48.0)
    assert percentile([], 50.0) == 0.0
    assert percentile([42.0], 95.0) == 42.0

    with pytest.raises(ValueError, match="Percentile"):
        percentile(values, 101.0)


def test_labeler_agreement_metrics() -> None:
    """Verify exact agreement, within-1 agreement, and quadratic weighted Cohen's kappa."""
    perfect = labeler_agreement([0, 1, 2, 3], [0, 1, 2, 3])
    assert perfect["exact_agreement"] == 1.0
    assert perfect["within_one_agreement"] == 1.0
    assert math.isclose(perfect["cohen_kappa"], 1.0, rel_tol=1e-12)

    partial = labeler_agreement([3, 2, 1, 0], [2, 2, 0, 0])
    assert math.isclose(partial["exact_agreement"], 0.5)
    assert math.isclose(partial["within_one_agreement"], 1.0)
    assert 0.5 < partial["cohen_kappa"] < 1.0

    empty = labeler_agreement([], [])
    assert empty["count"] == 0.0

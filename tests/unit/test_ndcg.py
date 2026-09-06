"""
Tests for NDCG.

The properties worth pinning down are that a perfect ordering scores 1, that
position matters, that stronger grades are worth more, and that the two
framings differ in exactly the intended way: the retrieval-aware ideal includes
items retrieval never proposed, so it can only ever score lower.
"""

import math

import pandas as pd
import pytest

from ranking_platform.evaluation.ndcg import (
    CANDIDATE_SET,
    RETRIEVAL_AWARE,
    build_full_relevance,
    dcg,
    ndcg_at_k,
    ndcg_per_user,
    summarize_ndcg,
)


# --------------------------------------------------------------------------
# DCG
# --------------------------------------------------------------------------


def test_dcg_of_nothing_is_zero():
    assert dcg([]) == 0.0


def test_dcg_of_all_zero_grades_is_zero():
    assert dcg([0, 0, 0]) == 0.0


def test_dcg_matches_the_formula():
    """(2^3-1)/log2(2) + (2^1-1)/log2(3) = 7 + 1/1.58496"""
    expected = 7.0 / math.log2(2) + 1.0 / math.log2(3)
    assert dcg([3, 1]) == pytest.approx(expected)


def test_dcg_rewards_earlier_positions():
    assert dcg([0, 3]) < dcg([3, 0])


def test_dcg_rewards_stronger_grades():
    """A purchase near the top beats a view near the top."""
    assert dcg([1, 0]) < dcg([3, 0])


# --------------------------------------------------------------------------
# NDCG
# --------------------------------------------------------------------------


def test_perfect_ordering_scores_one():
    assert ndcg_at_k([3, 2, 1, 0], k=4) == pytest.approx(1.0)


def test_reversed_ordering_scores_below_one():
    assert ndcg_at_k([0, 1, 2, 3], k=4) < 1.0


def test_ordering_with_no_relevance_is_undefined():
    """No achievable gain - the caller decides whether that is 0 or excluded."""
    assert math.isnan(ndcg_at_k([0, 0, 0], k=3))


def test_k_truncates_the_ranked_list():
    """The relevant item sits at position 3 and is invisible at k=2."""
    assert ndcg_at_k([0, 0, 3], k=2) == 0.0
    assert ndcg_at_k([0, 0, 3], k=3) > 0.0


@pytest.mark.parametrize("k", [0, -1])
def test_invalid_k_is_rejected(k):
    with pytest.raises(ValueError):
        ndcg_at_k([1], k=k)


def test_retrieval_aware_ideal_can_only_lower_the_score():
    """
    Candidate framing: we retrieved one grade-2 item and ranked it first, so
    the ordering is perfect. Retrieval-aware: the user also had a grade-3 item
    that was never retrieved, so the same ordering is no longer perfect.
    """
    candidate_framing = ndcg_at_k([2], k=10)
    retrieval_aware = ndcg_at_k([2], k=10, ideal_relevances=[3, 2])

    assert candidate_framing == pytest.approx(1.0)
    assert retrieval_aware < candidate_framing


def test_retrieval_aware_matches_when_everything_was_retrieved():
    assert ndcg_at_k([3, 1], k=10, ideal_relevances=[3, 1]) == pytest.approx(1.0)


# --------------------------------------------------------------------------
# Per-user and summary
# --------------------------------------------------------------------------


@pytest.fixture
def scored():
    """User 1 ranks its relevant item first; user 2 has nothing relevant."""
    return pd.DataFrame(
        {
            "user_id": [1, 1, 2, 2],
            "item_id": [10, 11, 20, 21],
            "relevance": [2, 0, 0, 0],
        }
    )


def test_per_user_reports_one_row_per_user(scored):
    per_user = ndcg_per_user(scored, k=10)

    assert list(per_user["user_id"]) == [1, 2]
    assert list(per_user["n_candidates"]) == [2, 2]
    assert list(per_user["n_relevant"]) == [1, 0]


def test_per_user_does_not_reorder(scored):
    """Ordering is the caller's responsibility, so tie-breaking stays explicit."""
    reversed_order = scored.iloc[::-1]

    forward = ndcg_per_user(scored, k=10).set_index("user_id")
    backward = ndcg_per_user(reversed_order, k=10).set_index("user_id")

    assert forward.loc[1, "ndcg@10"] == pytest.approx(1.0)
    assert backward.loc[1, "ndcg@10"] < 1.0


def test_candidate_framing_excludes_users_with_nothing_relevant(scored):
    """Charging ranking for a retrieval failure would misattribute the blame."""
    summary = summarize_ndcg(ndcg_per_user(scored, k=10), k=10, framing=CANDIDATE_SET)

    assert summary["users_scored"] == 1
    assert summary["users_total"] == 2
    assert summary["ndcg@10"] == pytest.approx(1.0)


def test_retrieval_aware_framing_scores_those_users_zero(scored):
    """From the user's point of view the system did fail, so it counts."""
    summary = summarize_ndcg(
        ndcg_per_user(scored, k=10), k=10, framing=RETRIEVAL_AWARE
    )

    assert summary["users_scored"] == 2
    assert summary["ndcg@10"] == pytest.approx(0.5)


def test_unknown_framing_is_rejected(scored):
    with pytest.raises(ValueError):
        summarize_ndcg(ndcg_per_user(scored, k=10), k=10, framing="sideways")


# --------------------------------------------------------------------------
# Full relevance for the retrieval-aware ideal
# --------------------------------------------------------------------------


def test_full_relevance_grades_every_label_window_item():
    labels = pd.DataFrame(
        {
            "user_id": [1, 1, 2],
            "item_id": [10, 11, 20],
            "label": [0, 2, 1],
        }
    )

    full = build_full_relevance(labels)

    assert sorted(full[1]) == [1, 3]  # view -> 1, purchase -> 3
    assert full[2] == [2]  # click -> 2


def test_full_relevance_takes_the_strongest_grade_per_pair():
    labels = pd.DataFrame(
        {"user_id": [1, 1], "item_id": [10, 10], "label": [0, 2]}
    )

    assert build_full_relevance(labels)[1] == [3]

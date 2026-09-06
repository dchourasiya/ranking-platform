"""
Tests for Recall@K evaluation.

The subtle parts are the ones worth pinning down: that macro and micro averages
really are computed differently, that a user with ground truth but no
candidates counts as a zero rather than vanishing from the denominator, and
that combined recall is always reported alongside the larger candidate budget
that produced it.
"""

import pandas as pd
import pytest

from ranking_platform.candidates.schema import CANDIDATE_COLUMNS
from ranking_platform.evaluation.recall import (
    COMBINED,
    build_ground_truth,
    compare_source_sets,
    evaluate_sources,
    recall_per_user,
    summarize_recall,
    truncate_to_k,
)


def candidate_frame(rows, source="popularity"):
    """Build a candidate frame from (user_id, item_id) pairs, ranked in order."""
    frame = pd.DataFrame(rows, columns=["user_id", "item_id"])
    frame["source"] = source
    frame["raw_score"] = 1.0
    frame["source_rank"] = frame.groupby("user_id").cumcount() + 1
    return frame[CANDIDATE_COLUMNS]


@pytest.fixture
def ground_truth():
    """User 1 has one true item; user 2 has four."""
    return {1: frozenset({10}), 2: frozenset({20, 21, 22, 23})}


# --------------------------------------------------------------------------
# Ground truth
# --------------------------------------------------------------------------


def test_ground_truth_maps_users_to_their_items():
    interactions = pd.DataFrame(
        {"user_id": [1, 1, 2], "item_id": [10, 11, 20]}
    )

    assert build_ground_truth(interactions) == {
        1: frozenset({10, 11}),
        2: frozenset({20}),
    }


def test_ground_truth_deduplicates_repeat_interactions():
    """Viewing the same item three times is one item to retrieve, not three."""
    interactions = pd.DataFrame(
        {"user_id": [1, 1, 1], "item_id": [10, 10, 10]}
    )

    assert build_ground_truth(interactions) == {1: frozenset({10})}


def test_ground_truth_requires_its_columns():
    with pytest.raises(KeyError):
        build_ground_truth(pd.DataFrame({"user_id": [1]}))


# --------------------------------------------------------------------------
# Truncation
# --------------------------------------------------------------------------


def test_truncate_keeps_only_the_top_k_per_user():
    candidates = candidate_frame([(1, 10), (1, 11), (1, 12), (2, 20), (2, 21)])

    truncated = truncate_to_k(candidates, 2)

    assert list(truncated[truncated["user_id"] == 1]["item_id"]) == [10, 11]
    assert list(truncated[truncated["user_id"] == 2]["item_id"]) == [20, 21]


def test_truncate_is_a_no_op_when_k_exceeds_the_list():
    candidates = candidate_frame([(1, 10), (1, 11)])

    assert len(truncate_to_k(candidates, 100)) == 2


@pytest.mark.parametrize("k", [0, -1])
def test_truncate_rejects_invalid_k(k):
    with pytest.raises(ValueError):
        truncate_to_k(candidate_frame([(1, 10)]), k)


# --------------------------------------------------------------------------
# Per-user recall
# --------------------------------------------------------------------------


def test_perfect_retrieval_scores_one(ground_truth):
    candidates = candidate_frame(
        [(1, 10), (2, 20), (2, 21), (2, 22), (2, 23)]
    )

    per_user = recall_per_user(candidates, ground_truth).set_index("user_id")

    assert per_user.loc[1, "recall"] == 1.0
    assert per_user.loc[2, "recall"] == 1.0


def test_retrieving_nothing_relevant_scores_zero(ground_truth):
    candidates = candidate_frame([(1, 999), (2, 998)])

    per_user = recall_per_user(candidates, ground_truth).set_index("user_id")

    assert per_user.loc[1, "recall"] == 0.0
    assert per_user.loc[2, "recall"] == 0.0


def test_partial_retrieval_is_a_fraction_of_ground_truth(ground_truth):
    candidates = candidate_frame([(2, 20), (2, 21)])

    per_user = recall_per_user(candidates, ground_truth).set_index("user_id")

    assert per_user.loc[2, "recall"] == 0.5
    assert per_user.loc[2, "n_hits"] == 2
    assert per_user.loc[2, "n_truth"] == 4


def test_users_with_no_candidates_score_zero_and_are_still_counted(ground_truth):
    """
    A source that declines to serve a user has failed to retrieve, and must not
    be flattered by dropping that user from the denominator.
    """
    candidates = candidate_frame([(1, 10)])

    per_user = recall_per_user(candidates, ground_truth)

    assert len(per_user) == 2
    row = per_user.set_index("user_id").loc[2]
    assert row["n_candidates"] == 0
    assert row["recall"] == 0.0


def test_extra_candidates_beyond_ground_truth_do_not_reduce_recall(ground_truth):
    """Recall ignores precision - retrieving junk alongside a hit is still a hit."""
    candidates = candidate_frame([(1, 10), (1, 900), (1, 901)])

    per_user = recall_per_user(candidates, ground_truth).set_index("user_id")

    assert per_user.loc[1, "recall"] == 1.0


def test_empty_ground_truth_is_rejected():
    with pytest.raises(ValueError):
        recall_per_user(candidate_frame([(1, 10)]), {})


# --------------------------------------------------------------------------
# Summary statistics
# --------------------------------------------------------------------------


def test_macro_and_micro_averages_differ_as_expected(ground_truth):
    """
    User 1: 1 of 1 retrieved -> recall 1.00
    User 2: 1 of 4 retrieved -> recall 0.25

    macro = (1.00 + 0.25) / 2      = 0.625   every user counts equally
    micro = (1 + 1) / (1 + 4)      = 0.400   heavy users dominate
    """
    candidates = candidate_frame([(1, 10), (2, 20)])

    summary = summarize_recall(recall_per_user(candidates, ground_truth))

    assert summary["recall_macro"] == pytest.approx(0.625)
    assert summary["recall_micro"] == pytest.approx(0.400)


def test_summary_reports_candidate_budget_and_coverage(ground_truth):
    candidates = candidate_frame([(1, 10), (1, 11), (1, 12)])

    summary = summarize_recall(recall_per_user(candidates, ground_truth))

    assert summary["mean_candidates"] == pytest.approx(1.5)  # (3 + 0) / 2
    assert summary["users_evaluated"] == 2
    assert summary["users_with_candidates"] == 1


# --------------------------------------------------------------------------
# Multi-source evaluation
# --------------------------------------------------------------------------


@pytest.fixture
def two_sources():
    return {
        "popularity": candidate_frame([(1, 10), (1, 90)], source="popularity"),
        "history": candidate_frame([(1, 91), (1, 92)], source="history"),
    }


def test_evaluate_reports_a_row_per_source_and_k(two_sources, ground_truth):
    report = evaluate_sources(two_sources, ground_truth, k_values=[1, 2])

    assert len(report) == 6  # 2 sources + combined, at 2 values of k
    assert set(report["source"]) == {"popularity", "history", COMBINED}
    assert set(report["k"]) == {1, 2}


def test_combined_recall_is_at_least_the_best_single_source(
    two_sources, ground_truth
):
    report = evaluate_sources(two_sources, ground_truth, k_values=[2]).set_index(
        "source"
    )

    best_single = max(
        report.loc["popularity", "recall_macro"],
        report.loc["history", "recall_macro"],
    )
    assert report.loc[COMBINED, "recall_macro"] >= best_single


def test_combined_uses_a_larger_candidate_budget(two_sources, ground_truth):
    """
    The whole reason recall and budget are reported together: the union is
    bigger, so its recall is not comparable to a single source at the same k.
    """
    report = evaluate_sources(two_sources, ground_truth, k_values=[2]).set_index(
        "source"
    )

    assert report.loc[COMBINED, "mean_candidates"] > report.loc[
        "popularity", "mean_candidates"
    ]


def test_recall_never_decreases_as_k_grows(two_sources, ground_truth):
    report = evaluate_sources(two_sources, ground_truth, k_values=[1, 2])

    for _, group in report.groupby("source"):
        recalls = group.sort_values("k")["recall_macro"].tolist()
        assert recalls == sorted(recalls)


def test_combined_can_be_disabled(two_sources, ground_truth):
    report = evaluate_sources(
        two_sources, ground_truth, k_values=[2], include_combined=False
    )

    assert COMBINED not in set(report["source"])


def test_at_least_one_k_is_required(two_sources, ground_truth):
    with pytest.raises(ValueError):
        evaluate_sources(two_sources, ground_truth, k_values=[])


# --------------------------------------------------------------------------
# Ablation across named source subsets
# --------------------------------------------------------------------------


def test_comparison_reports_a_row_per_variant_and_k(two_sources, ground_truth):
    report = compare_source_sets(
        two_sources,
        ground_truth,
        k_values=[1, 2],
        source_sets={"both": ["popularity", "history"], "one": ["popularity"]},
    )

    assert len(report) == 4
    assert set(report["variant"]) == {"both", "one"}


def test_dropping_a_source_cannot_increase_recall(two_sources, ground_truth):
    report = compare_source_sets(
        two_sources,
        ground_truth,
        k_values=[2],
        source_sets={"both": ["popularity", "history"], "one": ["popularity"]},
    ).set_index("variant")

    assert report.loc["one", "recall_macro"] <= report.loc["both", "recall_macro"]


def test_dropping_a_source_cannot_increase_the_candidate_budget(
    two_sources, ground_truth
):
    """The saving side of the ablation - fewer sources means fewer candidates."""
    report = compare_source_sets(
        two_sources,
        ground_truth,
        k_values=[2],
        source_sets={"both": ["popularity", "history"], "one": ["popularity"]},
    ).set_index("variant")

    assert report.loc["one", "mean_candidates"] <= report.loc["both", "mean_candidates"]


def test_comparison_rejects_an_unknown_source(two_sources, ground_truth):
    with pytest.raises(KeyError):
        compare_source_sets(
            two_sources,
            ground_truth,
            k_values=[1],
            source_sets={"bad": ["nonexistent"]},
        )


def test_comparison_requires_at_least_one_variant(two_sources, ground_truth):
    with pytest.raises(ValueError):
        compare_source_sets(two_sources, ground_truth, k_values=[1], source_sets={})

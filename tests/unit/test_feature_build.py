"""
Tests for the ranking dataset builder.

Feature values are asserted against a tiny hand-built history where every
expected number can be worked out by hand. The most important tests are the
point-in-time ones at the bottom: they assert that nothing in the label window
can reach a feature, which is the property that separates an honest offline
metric from a fantasy.
"""

import pandas as pd
import pytest

from ranking_platform.features.build import (
    DATASET_COLUMNS,
    FEATURE_COLUMNS,
    build_ranking_dataset,
    build_relevance,
)
from ranking_platform.features.windows import RankingWindow

CUTOFF = pd.Timestamp("2025-03-01")


@pytest.fixture
def window():
    return RankingWindow(
        name="probe",
        cutoff=CUTOFF,
        label_end=pd.Timestamp("2025-04-01"),
        lookback=pd.Timedelta(days=30),
    )


@pytest.fixture
def items():
    return pd.DataFrame(
        {
            "item_id": [10, 11, 12, 13],
            "category": ["A", "B", "A", "A"],
            "quality_score": [0.9, 0.5, 0.7, 0.3],
            "price": [10.0, 20.0, 30.0, 40.0],
        }
    )


@pytest.fixture
def users():
    return pd.DataFrame({"user_id": [1, 2], "preferred_category": ["A", "B"]})


@pytest.fixture
def interactions():
    """
    Before the lookback (must be ignored):  u1-i13 on 2024-12-01
    History window:
        u1-i10 2025-02-01 view      u1-i10 2025-02-05 click
        u1-i11 2025-02-10 view      u2-i10 2025-02-15 purchase
    Label window:
        u1-i12 2025-03-05 click     u1-i10 2025-03-10 purchase
        u2-i11 2025-03-15 view
        u2-i10 2025-03-20 view  +  u2-i10 2025-03-25 purchase   (max grade wins)
    """
    rows = [
        (1, 13, "2024-12-01", 0),
        (1, 10, "2025-02-01", 0),
        (1, 10, "2025-02-05", 1),
        (1, 11, "2025-02-10", 0),
        (2, 10, "2025-02-15", 2),
        (1, 12, "2025-03-05", 1),
        (1, 10, "2025-03-10", 2),
        (2, 11, "2025-03-15", 0),
        (2, 10, "2025-03-20", 0),
        (2, 10, "2025-03-25", 2),
    ]
    return pd.DataFrame(
        {
            "user_id": [r[0] for r in rows],
            "item_id": [r[1] for r in rows],
            "timestamp": pd.to_datetime([r[2] for r in rows]),
            "label": [r[3] for r in rows],
        }
    )


@pytest.fixture
def dataset(window, interactions, users, items):
    return build_ranking_dataset(window, interactions, users, items, k=10)


def row_for(dataset, user_id, item_id):
    match = dataset[
        (dataset["user_id"] == user_id) & (dataset["item_id"] == item_id)
    ]
    assert len(match) == 1, f"expected exactly one row for ({user_id}, {item_id})"
    return match.iloc[0]


# --------------------------------------------------------------------------
# Shape
# --------------------------------------------------------------------------


def test_dataset_has_the_agreed_columns(dataset):
    assert list(dataset.columns) == DATASET_COLUMNS


def test_exactly_fifteen_features(dataset):
    assert len(FEATURE_COLUMNS) == 15


def test_one_row_per_user_item_pair(dataset):
    assert not dataset.duplicated(["user_id", "item_id"]).any()


def test_no_missing_values(dataset):
    assert dataset.isnull().sum().sum() == 0


def test_only_users_active_in_the_label_window_appear(dataset):
    assert set(dataset["user_id"]) == {1, 2}


# --------------------------------------------------------------------------
# Relevance grading
# --------------------------------------------------------------------------


def test_relevance_grades_shift_above_the_no_interaction_case(window, interactions):
    graded = build_relevance(window.labels(interactions)).set_index(
        ["user_id", "item_id"]
    )["relevance"]

    assert graded.loc[(2, 11)] == 1  # view
    assert graded.loc[(1, 12)] == 2  # click
    assert graded.loc[(1, 10)] == 3  # purchase


def test_strongest_grade_wins_for_repeated_pairs(window, interactions):
    """u2-i10 was viewed then purchased in the label window."""
    graded = build_relevance(window.labels(interactions)).set_index(
        ["user_id", "item_id"]
    )["relevance"]

    assert graded.loc[(2, 10)] == 3


def test_uninteracted_candidates_score_zero(dataset):
    assert row_for(dataset, 1, 13)["relevance"] == 0


def test_a_view_is_distinguishable_from_no_interaction(dataset):
    assert row_for(dataset, 2, 11)["relevance"] == 1
    assert row_for(dataset, 1, 13)["relevance"] == 0


# --------------------------------------------------------------------------
# User features
# --------------------------------------------------------------------------


def test_user_prior_interactions_counts_only_the_history_window(dataset):
    """u1 has 3 history rows; the 2024-12-01 event is outside the lookback."""
    assert row_for(dataset, 1, 10)["user_prior_interactions"] == 3


def test_user_engagement_rate_is_the_share_of_non_views(dataset):
    """u1 history labels are view, click, view -> 1 of 3."""
    assert row_for(dataset, 1, 10)["user_engagement_rate"] == pytest.approx(1 / 3)


def test_user_distinct_categories_counts_history_categories(dataset):
    """u1 touched i10 (A) and i11 (B)."""
    assert row_for(dataset, 1, 10)["user_distinct_categories"] == 2


def test_user_days_since_last_measures_back_from_the_cutoff(dataset):
    """u1's last history event is 2025-02-10, cutoff is 2025-03-01."""
    assert row_for(dataset, 1, 10)["user_days_since_last"] == pytest.approx(19.0)


# --------------------------------------------------------------------------
# Item features
# --------------------------------------------------------------------------


def test_item_prior_interactions_counts_all_users(dataset):
    """i10 was touched twice by u1 and once by u2 in history."""
    assert row_for(dataset, 1, 10)["item_prior_interactions"] == 3


def test_item_static_attributes_are_carried_through(dataset):
    row = row_for(dataset, 1, 10)
    assert row["item_quality_score"] == pytest.approx(0.9)
    assert row["item_price"] == pytest.approx(10.0)


def test_item_with_no_history_gets_zeroed_counts(dataset):
    """i12 appears only in the label window, so it has no history."""
    row = row_for(dataset, 1, 12)
    assert row["item_prior_interactions"] == 0
    assert row["item_engagement_rate"] == 0.0


def test_days_since_last_saturates_at_the_lookback(dataset, window):
    """'Not seen in at least this long' rather than an unknown."""
    lookback_days = window.lookback.total_seconds() / 86400.0
    assert row_for(dataset, 1, 12)["item_days_since_last"] == pytest.approx(
        lookback_days
    )


# --------------------------------------------------------------------------
# User-item features
# --------------------------------------------------------------------------


def test_has_seen_item_is_true_for_a_prior_pair(dataset):
    assert row_for(dataset, 1, 10)["has_seen_item"]


def test_has_seen_item_is_false_for_an_unseen_pair(dataset):
    assert not row_for(dataset, 1, 12)["has_seen_item"]


def test_user_item_prior_interactions_counts_the_pair(dataset):
    assert row_for(dataset, 1, 10)["user_item_prior_interactions"] == 2
    assert row_for(dataset, 1, 12)["user_item_prior_interactions"] == 0


def test_category_match_compares_item_to_stated_preference(dataset):
    assert row_for(dataset, 1, 10)["category_match"]  # i10 is A, u1 prefers A
    assert not row_for(dataset, 1, 11)["category_match"]  # i11 is B


def test_user_category_affinity_is_the_revealed_share(dataset):
    """u1 history: 2 of 3 interactions were with category A items."""
    assert row_for(dataset, 1, 10)["user_category_affinity"] == pytest.approx(2 / 3)


def test_retrieval_provenance_is_carried_into_features(dataset):
    assert (dataset["retrieved_n_sources"] >= 1).all()
    assert (dataset["retrieved_best_rank"] >= 1).all()


# --------------------------------------------------------------------------
# Point-in-time correctness - the tests that matter most
# --------------------------------------------------------------------------


def test_label_window_events_never_set_has_seen_item(dataset):
    """
    u1 interacts with i12 during the label window and nowhere else. Computed
    over all time, has_seen_item would be True - which is the answer, not a
    feature. It must be False.
    """
    row = row_for(dataset, 1, 12)

    assert not row["has_seen_item"]
    assert row["user_item_prior_interactions"] == 0
    assert row["relevance"] == 2  # it really was a click, in the label window


def test_features_are_unchanged_by_extra_label_window_activity(
    window, interactions, users, items
):
    """
    The strongest available check: add more events *after* the cutoff and every
    feature must stay identical. Only relevance may move. If any feature reads
    the future, this test fails.
    """
    baseline = build_ranking_dataset(window, interactions, users, items, k=10)

    extra = pd.DataFrame(
        {
            "user_id": [1, 1, 2],
            "item_id": [10, 11, 10],
            "timestamp": pd.to_datetime(["2025-03-28", "2025-03-29", "2025-03-30"]),
            "label": [2, 2, 2],
        }
    )
    noisier = build_ranking_dataset(
        window,
        pd.concat([interactions, extra], ignore_index=True),
        users,
        items,
        k=10,
    )

    key = ["user_id", "item_id"]
    assert baseline[key + FEATURE_COLUMNS].equals(noisier[key + FEATURE_COLUMNS])


def test_events_before_the_lookback_are_excluded_from_features(
    window, interactions, users, items
):
    """u1-i13 on 2024-12-01 is older than the 30-day lookback."""
    dataset = build_ranking_dataset(window, interactions, users, items, k=10)
    row = row_for(dataset, 1, 13)

    assert not row["has_seen_item"]
    assert row["user_item_prior_interactions"] == 0


def test_dataset_is_deterministic(window, interactions, users, items):
    first = build_ranking_dataset(window, interactions, users, items, k=10)
    second = build_ranking_dataset(window, interactions, users, items, k=10)

    assert first.equals(second)


def test_empty_label_window_yields_an_empty_dataset(interactions, users, items):
    barren = RankingWindow(
        name="barren",
        cutoff=pd.Timestamp("2026-01-01"),
        label_end=pd.Timestamp("2026-02-01"),
        lookback=pd.Timedelta(days=30),
    )

    dataset = build_ranking_dataset(barren, interactions, users, items, k=10)

    assert dataset.empty
    assert list(dataset.columns) == DATASET_COLUMNS

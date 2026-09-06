"""
Tests for the three candidate-generation strategies.

A small hand-built fixture is used so every expected rank can be reasoned about
directly. The counts are:

    item 10  seen 3 times  (electronics)
    item 11  seen 2 times  (books)
    item 12  seen 1 time   (electronics)
    item 13  never seen    (sports)

so the global popularity order is unambiguous, and each user's history has a
known recency order.
"""

import pandas as pd
import pytest

from ranking_platform.candidates.popularity import generate_popularity_candidates
from ranking_platform.candidates.preferred_category import (
    generate_preferred_category_candidates,
)
from ranking_platform.candidates.schema import (
    CANDIDATE_COLUMNS,
    SOURCE,
    SOURCE_POPULARITY,
    SOURCE_PREFERRED_CATEGORY,
    SOURCE_RANK,
    SOURCE_USER_HISTORY,
    empty_candidates,
    validate_candidates,
)
from ranking_platform.candidates.user_history import generate_user_history_candidates


@pytest.fixture
def train():
    rows = [
        (1, 10, "2025-01-01"),
        (2, 10, "2025-01-02"),
        (3, 10, "2025-01-03"),
        (1, 11, "2025-01-04"),
        (2, 11, "2025-01-05"),
        (1, 12, "2025-01-06"),
    ]
    return pd.DataFrame(
        {
            "user_id": [r[0] for r in rows],
            "item_id": [r[1] for r in rows],
            "timestamp": pd.to_datetime([r[2] for r in rows]),
        }
    )


@pytest.fixture
def items():
    return pd.DataFrame(
        {
            "item_id": [10, 11, 12, 13],
            "category": ["electronics", "books", "electronics", "sports"],
        }
    )


@pytest.fixture
def users():
    return pd.DataFrame(
        {
            "user_id": [1, 2, 3, 4],
            "preferred_category": ["electronics", "books", "sports", "books"],
        }
    )


@pytest.fixture
def all_strategies(train, users, items):
    """Every strategy invoked the same way, for shared-contract tests."""
    return {
        SOURCE_POPULARITY: generate_popularity_candidates(train, [1, 2, 3], k=3),
        SOURCE_PREFERRED_CATEGORY: generate_preferred_category_candidates(
            train, users, items, k=3
        ),
        SOURCE_USER_HISTORY: generate_user_history_candidates(train, [1, 2, 3], k=3),
    }


# --------------------------------------------------------------------------
# The shared contract - every strategy must honour it identically
# --------------------------------------------------------------------------


def test_every_strategy_returns_the_agreed_columns(all_strategies):
    for candidates in all_strategies.values():
        assert list(candidates.columns) == CANDIDATE_COLUMNS


def test_every_strategy_returns_the_agreed_dtypes(all_strategies):
    for candidates in all_strategies.values():
        assert candidates["user_id"].dtype == "int64"
        assert candidates["item_id"].dtype == "int64"
        assert candidates["raw_score"].dtype == "float64"
        assert candidates["source_rank"].dtype == "int64"


def test_every_strategy_labels_its_own_source(all_strategies):
    for expected_source, candidates in all_strategies.items():
        assert set(candidates[SOURCE]) == {expected_source}


def test_every_strategy_passes_validation(all_strategies):
    for expected_source, candidates in all_strategies.items():
        validate_candidates(candidates, expected_source=expected_source)


def test_every_strategy_ranks_contiguously_from_one(all_strategies):
    for candidates in all_strategies.values():
        for _, group in candidates.groupby("user_id"):
            assert sorted(group[SOURCE_RANK]) == list(range(1, len(group) + 1))


def test_every_strategy_respects_k(train, users, items):
    for candidates in (
        generate_popularity_candidates(train, [1, 2, 3], k=2),
        generate_preferred_category_candidates(train, users, items, k=2),
        generate_user_history_candidates(train, [1, 2, 3], k=2),
    ):
        assert candidates.groupby("user_id").size().max() <= 2


def test_every_strategy_is_deterministic(train, users, items):
    for generate in (
        lambda: generate_popularity_candidates(train, [1, 2, 3], k=3),
        lambda: generate_preferred_category_candidates(train, users, items, k=3),
        lambda: generate_user_history_candidates(train, [1, 2, 3], k=3),
    ):
        assert generate().equals(generate())


def test_every_strategy_handles_empty_training_data(users, items):
    empty = pd.DataFrame({"user_id": [], "item_id": [], "timestamp": []})

    for candidates in (
        generate_popularity_candidates(empty, [1, 2], k=3),
        generate_user_history_candidates(empty, [1, 2], k=3),
    ):
        assert candidates.empty
        assert list(candidates.columns) == CANDIDATE_COLUMNS


def test_empty_candidates_helper_has_the_right_shape():
    frame = empty_candidates()
    assert frame.empty
    assert list(frame.columns) == CANDIDATE_COLUMNS


@pytest.mark.parametrize("k", [0, -1])
def test_invalid_k_is_rejected(train, k):
    with pytest.raises(ValueError):
        generate_popularity_candidates(train, [1], k=k)


# --------------------------------------------------------------------------
# Global popularity
# --------------------------------------------------------------------------


def test_popularity_is_ordered_by_training_count(train):
    candidates = generate_popularity_candidates(train, [1], k=3)

    assert list(candidates["item_id"]) == [10, 11, 12]
    assert list(candidates["raw_score"]) == [3.0, 2.0, 1.0]


def test_popularity_is_identical_for_every_user(train):
    candidates = generate_popularity_candidates(train, [1, 2, 3], k=3)

    per_user = {
        user_id: list(group.sort_values(SOURCE_RANK)["item_id"])
        for user_id, group in candidates.groupby("user_id")
    }
    assert per_user[1] == per_user[2] == per_user[3]


def test_popularity_breaks_ties_by_item_id():
    tied = pd.DataFrame(
        {
            "user_id": [1, 1, 1],
            "item_id": [30, 20, 10],
            "timestamp": pd.to_datetime(["2025-01-01"] * 3),
        }
    )

    candidates = generate_popularity_candidates(tied, [1], k=3)

    assert list(candidates["item_id"]) == [10, 20, 30]


def test_popularity_deduplicates_requested_users(train):
    candidates = generate_popularity_candidates(train, [1, 1, 1], k=3)

    assert set(candidates["user_id"]) == {1}
    validate_candidates(candidates)


# --------------------------------------------------------------------------
# Preferred category
# --------------------------------------------------------------------------


def test_preferred_category_only_returns_that_users_category(
    train, users, items
):
    candidates = generate_preferred_category_candidates(train, users, items, k=5)

    category_of = items.set_index("item_id")["category"].to_dict()
    preferred_of = users.set_index("user_id")["preferred_category"].to_dict()

    for row in candidates.itertuples():
        assert category_of[row.item_id] == preferred_of[row.user_id]


def test_preferred_category_differs_between_users(train, users, items):
    candidates = generate_preferred_category_candidates(train, users, items, k=5)

    electronics_user = set(candidates[candidates["user_id"] == 1]["item_id"])
    books_user = set(candidates[candidates["user_id"] == 2]["item_id"])

    assert electronics_user == {10, 12}
    assert books_user == {11}
    assert not electronics_user & books_user


def test_preferred_category_ranks_by_popularity_within_the_category(
    train, users, items
):
    candidates = generate_preferred_category_candidates(train, users, items, k=5)
    electronics = candidates[candidates["user_id"] == 1].sort_values(SOURCE_RANK)

    assert list(electronics["item_id"]) == [10, 12]


def test_preferred_category_includes_items_with_no_training_history(
    train, users, items
):
    """Item 13 is never interacted with, but it is the only sports item."""
    candidates = generate_preferred_category_candidates(train, users, items, k=5)
    sports_user = candidates[candidates["user_id"] == 3]

    assert list(sports_user["item_id"]) == [13]
    assert list(sports_user["raw_score"]) == [0.0]


def test_preferred_category_requires_its_columns(train, users, items):
    with pytest.raises(KeyError):
        generate_preferred_category_candidates(
            train, users.drop(columns="preferred_category"), items, k=3
        )
    with pytest.raises(KeyError):
        generate_preferred_category_candidates(
            train, users, items.drop(columns="category"), k=3
        )


# --------------------------------------------------------------------------
# User history
# --------------------------------------------------------------------------


def test_user_history_only_returns_that_users_own_items(train):
    candidates = generate_user_history_candidates(train, [1, 2, 3], k=5)

    for user_id, group in candidates.groupby("user_id"):
        seen = set(train[train["user_id"] == user_id]["item_id"])
        assert set(group["item_id"]) <= seen


def test_user_history_is_ordered_by_recency_when_counts_tie(train):
    candidates = generate_user_history_candidates(train, [1], k=5)

    # user 1 saw item 12 last (Jan 6), then 11 (Jan 4), then 10 (Jan 1)
    assert list(candidates.sort_values(SOURCE_RANK)["item_id"]) == [12, 11, 10]


def test_user_history_prefers_repeated_items_over_recent_ones():
    repeated = pd.DataFrame(
        {
            "user_id": [1, 1, 1],
            "item_id": [10, 10, 11],
            "timestamp": pd.to_datetime(["2025-01-01", "2025-01-02", "2025-01-09"]),
        }
    )

    candidates = generate_user_history_candidates(repeated, [1], k=5)

    assert list(candidates.sort_values(SOURCE_RANK)["item_id"]) == [10, 11]
    assert list(candidates.sort_values(SOURCE_RANK)["raw_score"]) == [2.0, 1.0]


def test_user_history_is_personalised(train):
    candidates = generate_user_history_candidates(train, [1, 2, 3], k=5)

    per_user = {
        user_id: set(group["item_id"])
        for user_id, group in candidates.groupby("user_id")
    }
    assert per_user[1] != per_user[2]
    assert per_user[3] == {10}


def test_user_history_returns_nothing_for_a_user_with_no_history(train):
    """The cold-start case this source structurally cannot serve."""
    candidates = generate_user_history_candidates(train, [4], k=5)

    assert candidates.empty
    assert list(candidates.columns) == CANDIDATE_COLUMNS


def test_user_history_requires_a_timestamp_column(train):
    with pytest.raises(KeyError):
        generate_user_history_candidates(
            train.drop(columns="timestamp"), [1], k=3
        )

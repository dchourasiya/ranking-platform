"""
Tests for the global chronological train / validation / test split.

The properties that matter are ordering and partition: no training row may be
later than a row it is used to predict, and every input row must land in
exactly one split. Most tests use a small hand-built frame with one row per day
so the expected boundaries can be reasoned about directly.
"""

import pandas as pd
import pytest

from ranking_platform.ingestion.generate_synthetic import (
    generate_interactions,
    generate_items,
    generate_users,
)
from ranking_platform.splits.time_split import (
    TEST,
    TRAIN,
    VALIDATION,
    SplitBoundaries,
    assign_splits,
    boundaries_from_interactions,
    compute_boundaries,
    split_interactions,
    summarize_splits,
)


@pytest.fixture
def daily_interactions():
    """100 rows, one per day, so a 70/15/15 time split is 70/15/15 rows."""
    start = pd.Timestamp("2025-01-01")
    return pd.DataFrame(
        {
            "user_id": [i % 7 for i in range(100)],
            "item_id": [i % 11 for i in range(100)],
            "timestamp": [start + pd.Timedelta(days=i) for i in range(100)],
            "label": [i % 3 for i in range(100)],
        }
    )


@pytest.fixture
def generated_interactions():
    users = generate_users(n_users=40)
    items = generate_items(n_items=30)
    return generate_interactions(users, items, n_interactions=400)


# --------------------------------------------------------------------------
# Boundary arithmetic
# --------------------------------------------------------------------------


def test_boundaries_divide_elapsed_time_by_fraction():
    first = pd.Timestamp("2025-01-01")
    last = first + pd.Timedelta(days=100)

    boundaries = compute_boundaries(first, last)

    assert boundaries.duration(TRAIN) / boundaries.span == pytest.approx(0.70)
    assert boundaries.duration(VALIDATION) / boundaries.span == pytest.approx(0.15)
    assert boundaries.duration(TEST) / boundaries.span == pytest.approx(0.15)


def test_boundaries_are_ordered():
    boundaries = compute_boundaries(
        pd.Timestamp("2025-01-01"), pd.Timestamp("2025-06-30")
    )

    assert boundaries.first_timestamp < boundaries.train_end
    assert boundaries.train_end < boundaries.validation_end
    assert boundaries.validation_end < boundaries.last_timestamp


def test_custom_fractions_are_respected():
    boundaries = compute_boundaries(
        pd.Timestamp("2025-01-01"),
        pd.Timestamp("2025-01-01") + pd.Timedelta(days=100),
        train_fraction=0.50,
        validation_fraction=0.25,
    )

    assert boundaries.duration(TRAIN) / boundaries.span == pytest.approx(0.50)
    assert boundaries.duration(VALIDATION) / boundaries.span == pytest.approx(0.25)
    assert boundaries.duration(TEST) / boundaries.span == pytest.approx(0.25)


def test_boundaries_derived_from_the_data_window(daily_interactions):
    boundaries = boundaries_from_interactions(daily_interactions)

    assert boundaries.first_timestamp == daily_interactions["timestamp"].min()
    assert boundaries.last_timestamp == daily_interactions["timestamp"].max()


@pytest.mark.parametrize(
    "train_fraction, validation_fraction",
    [(0.9, 0.15), (0.85, 0.15), (0.0, 0.15), (0.7, 0.0), (-0.1, 0.15)],
)
def test_invalid_fractions_are_rejected(train_fraction, validation_fraction):
    with pytest.raises(ValueError):
        compute_boundaries(
            pd.Timestamp("2025-01-01"),
            pd.Timestamp("2025-06-30"),
            train_fraction=train_fraction,
            validation_fraction=validation_fraction,
        )


def test_zero_elapsed_time_is_rejected():
    instant = pd.Timestamp("2025-01-01")
    with pytest.raises(ValueError):
        compute_boundaries(instant, instant)


def test_empty_table_is_rejected():
    empty = pd.DataFrame({"user_id": [], "item_id": [], "timestamp": []})
    with pytest.raises(ValueError):
        boundaries_from_interactions(empty)


def test_missing_timestamp_column_is_rejected():
    with pytest.raises(KeyError):
        boundaries_from_interactions(pd.DataFrame({"user_id": [1]}))


# --------------------------------------------------------------------------
# Partition: every row lands in exactly one split
# --------------------------------------------------------------------------


def test_split_sizes_match_the_time_fractions(daily_interactions):
    splits = split_interactions(daily_interactions)

    assert len(splits[TRAIN]) == 70
    assert len(splits[VALIDATION]) == 15
    assert len(splits[TEST]) == 15


def test_every_row_appears_exactly_once(generated_interactions):
    splits = split_interactions(generated_interactions)

    total = sum(len(frame) for frame in splits.values())
    assert total == len(generated_interactions)

    indices = pd.concat([frame.index.to_series() for frame in splits.values()])
    assert indices.is_unique
    assert set(indices) == set(generated_interactions.index)


def test_no_rows_are_shared_between_splits(generated_interactions):
    splits = split_interactions(generated_interactions)

    train, validation, test = (set(splits[n].index) for n in (TRAIN, VALIDATION, TEST))
    assert not train & validation
    assert not train & test
    assert not validation & test


# --------------------------------------------------------------------------
# The leakage properties
# --------------------------------------------------------------------------


def test_training_never_contains_a_later_timestamp_than_validation(
    generated_interactions,
):
    splits = split_interactions(generated_interactions)

    assert splits[TRAIN]["timestamp"].max() < splits[VALIDATION]["timestamp"].min()


def test_validation_never_contains_a_later_timestamp_than_test(
    generated_interactions,
):
    splits = split_interactions(generated_interactions)

    assert splits[VALIDATION]["timestamp"].max() < splits[TEST]["timestamp"].min()


def test_split_is_global_not_per_user(daily_interactions):
    """
    A per-user split would give every user rows in every split by construction.
    A global split assigns purely by timestamp, so a user active only early on
    must appear in training alone.
    """
    early_only = daily_interactions.copy()
    early_only.loc[early_only.index[:5], "user_id"] = 999

    splits = split_interactions(early_only)

    assert 999 in set(splits[TRAIN]["user_id"])
    assert 999 not in set(splits[VALIDATION]["user_id"])
    assert 999 not in set(splits[TEST]["user_id"])


def test_assignment_depends_only_on_the_row_timestamp(daily_interactions):
    """Shuffling rows must not change which split any row lands in."""
    boundaries = boundaries_from_interactions(daily_interactions)

    ordered = assign_splits(daily_interactions, boundaries)
    shuffled_frame = daily_interactions.sample(frac=1.0, random_state=0)
    shuffled = assign_splits(shuffled_frame, boundaries)

    assert shuffled.sort_index().equals(ordered.sort_index())


def test_split_is_deterministic(generated_interactions):
    first = split_interactions(generated_interactions)
    second = split_interactions(generated_interactions)

    for name in (TRAIN, VALIDATION, TEST):
        assert first[name].equals(second[name])


# --------------------------------------------------------------------------
# Half-open interval semantics
# --------------------------------------------------------------------------


def test_boundary_timestamps_belong_to_the_later_split():
    boundaries = SplitBoundaries(
        first_timestamp=pd.Timestamp("2025-01-01"),
        train_end=pd.Timestamp("2025-02-01"),
        validation_end=pd.Timestamp("2025-03-01"),
        last_timestamp=pd.Timestamp("2025-04-01"),
    )
    frame = pd.DataFrame(
        {
            "user_id": [1, 2, 3, 4],
            "item_id": [1, 2, 3, 4],
            "timestamp": pd.to_datetime(
                ["2025-01-31", "2025-02-01", "2025-02-28", "2025-03-01"]
            ),
        }
    )

    assert list(assign_splits(frame, boundaries)) == [
        TRAIN,
        VALIDATION,
        VALIDATION,
        TEST,
    ]


def test_explicit_boundaries_override_derivation(daily_interactions):
    boundaries = SplitBoundaries(
        first_timestamp=pd.Timestamp("2025-01-01"),
        train_end=pd.Timestamp("2025-01-11"),
        validation_end=pd.Timestamp("2025-01-21"),
        last_timestamp=pd.Timestamp("2025-04-10"),
    )

    splits = split_interactions(daily_interactions, boundaries=boundaries)

    assert len(splits[TRAIN]) == 10
    assert len(splits[VALIDATION]) == 10
    assert len(splits[TEST]) == 80


# --------------------------------------------------------------------------
# Summary reporting
# --------------------------------------------------------------------------


def test_summary_row_counts_match_the_splits(generated_interactions):
    boundaries = boundaries_from_interactions(generated_interactions)
    splits = split_interactions(generated_interactions, boundaries)

    summary = summarize_splits(splits, boundaries)

    assert list(summary["split"]) == [TRAIN, VALIDATION, TEST]
    assert summary["rows"].sum() == len(generated_interactions)
    for name in (TRAIN, VALIDATION, TEST):
        expected = len(splits[name])
        assert summary.loc[summary["split"] == name, "rows"].item() == expected


def test_summary_time_shares_match_requested_fractions(generated_interactions):
    boundaries = boundaries_from_interactions(generated_interactions)
    splits = split_interactions(generated_interactions, boundaries)

    summary = summarize_splits(splits, boundaries).set_index("split")

    assert summary.loc[TRAIN, "time_share"] == pytest.approx(0.70)
    assert summary.loc[VALIDATION, "time_share"] == pytest.approx(0.15)
    assert summary.loc[TEST, "time_share"] == pytest.approx(0.15)


def test_summary_counts_cold_start_users(daily_interactions):
    """A user appearing only after the training cutoff has no train history."""
    late_user = daily_interactions.copy()
    late_user.loc[late_user.index[-1], "user_id"] = 12345

    boundaries = boundaries_from_interactions(late_user)
    splits = split_interactions(late_user, boundaries)
    summary = summarize_splits(splits, boundaries).set_index("split")

    assert summary.loc[TEST, "users_without_train_history"] >= 1
    assert summary.loc[TRAIN, "users_without_train_history"] == 0


def test_train_split_is_fully_covered_by_its_own_history(generated_interactions):
    """Every training user is, trivially, a user with training history."""
    boundaries = boundaries_from_interactions(generated_interactions)
    splits = split_interactions(generated_interactions, boundaries)
    summary = summarize_splits(splits, boundaries).set_index("split")

    assert summary.loc[TRAIN, "users_with_train_history"] == summary.loc[TRAIN, "users"]
    assert summary.loc[TRAIN, "items_with_train_history"] == summary.loc[TRAIN, "items"]

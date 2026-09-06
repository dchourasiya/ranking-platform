"""
Tests for the history / cutoff / label windows.

These pin down the boundaries that make the whole ranking dataset honest: what
a feature is allowed to see, what supplies the label, and the guarantee that no
validation or test event is ever used as a training label.
"""

import pandas as pd
import pytest

from ranking_platform.features.windows import (
    DEFAULT_LOOKBACK_DAYS,
    TEST,
    TRAIN,
    VALIDATION,
    RankingWindow,
    build_ranking_windows,
)
from ranking_platform.splits.time_split import boundaries_from_interactions


@pytest.fixture
def interactions():
    """200 daily interactions, so window arithmetic is easy to reason about."""
    start = pd.Timestamp("2025-01-01")
    return pd.DataFrame(
        {
            "user_id": [i % 5 for i in range(200)],
            "item_id": [i % 9 for i in range(200)],
            "timestamp": [start + pd.Timedelta(days=i) for i in range(200)],
            "label": [i % 3 for i in range(200)],
        }
    )


@pytest.fixture
def windows(interactions):
    return build_ranking_windows(interactions)


# --------------------------------------------------------------------------
# Window construction
# --------------------------------------------------------------------------


def test_three_windows_are_built(windows):
    assert set(windows) == {TRAIN, VALIDATION, TEST}


def test_cutoffs_are_strictly_increasing(windows):
    assert windows[TRAIN].cutoff < windows[VALIDATION].cutoff
    assert windows[VALIDATION].cutoff < windows[TEST].cutoff


def test_validation_cutoff_is_the_train_split_boundary(interactions, windows):
    boundaries = boundaries_from_interactions(interactions)
    assert windows[VALIDATION].cutoff == boundaries.train_end


def test_test_cutoff_is_the_validation_split_boundary(interactions, windows):
    boundaries = boundaries_from_interactions(interactions)
    assert windows[TEST].cutoff == boundaries.validation_end


def test_train_label_window_is_carved_from_inside_the_training_split(
    interactions, windows
):
    """The training labels must not reach into validation."""
    boundaries = boundaries_from_interactions(interactions)

    assert windows[TRAIN].cutoff > boundaries.first_timestamp
    assert windows[TRAIN].label_end == boundaries.train_end


def test_all_windows_share_the_same_prediction_horizon(interactions, windows):
    boundaries = boundaries_from_interactions(interactions)
    horizon = boundaries.validation_end - boundaries.train_end

    assert windows[TRAIN].label_end - windows[TRAIN].cutoff == horizon
    assert windows[VALIDATION].label_end - windows[VALIDATION].cutoff == horizon


def test_every_window_uses_the_same_lookback(windows):
    lookbacks = {window.lookback for window in windows.values()}
    assert lookbacks == {pd.Timedelta(days=DEFAULT_LOOKBACK_DAYS)}


def test_test_window_runs_to_the_end_of_the_data(windows):
    assert windows[TEST].label_end is None


@pytest.mark.parametrize("lookback_days", [0, -5])
def test_invalid_lookback_is_rejected(interactions, lookback_days):
    with pytest.raises(ValueError):
        build_ranking_windows(interactions, lookback_days=lookback_days)


# --------------------------------------------------------------------------
# History and label selection
# --------------------------------------------------------------------------


def test_history_stops_strictly_before_the_cutoff(interactions, windows):
    for window in windows.values():
        history = window.history(interactions)
        assert history["timestamp"].max() < window.cutoff


def test_history_respects_the_lookback(interactions, windows):
    for window in windows.values():
        history = window.history(interactions)
        assert history["timestamp"].min() >= window.history_start


def test_labels_start_at_the_cutoff(interactions, windows):
    for window in windows.values():
        labels = window.labels(interactions)
        assert labels["timestamp"].min() >= window.cutoff


def test_history_and_labels_never_overlap(interactions, windows):
    for window in windows.values():
        history = window.history(interactions)
        labels = window.labels(interactions)
        assert not set(history.index) & set(labels.index)


def test_label_windows_are_disjoint_across_datasets(interactions, windows):
    train = windows[TRAIN].labels(interactions)
    validation = windows[VALIDATION].labels(interactions)
    test = windows[TEST].labels(interactions)

    assert train["timestamp"].max() < validation["timestamp"].min()
    assert validation["timestamp"].max() < test["timestamp"].min()


def test_no_validation_or_test_event_is_a_training_label(interactions, windows):
    train_labels = windows[TRAIN].labels(interactions)

    assert train_labels["timestamp"].max() < windows[VALIDATION].cutoff


def test_validation_history_never_reads_validation_labels(interactions, windows):
    """Validation features stop at the training boundary."""
    history = windows[VALIDATION].history(interactions)
    labels = windows[VALIDATION].labels(interactions)

    assert history["timestamp"].max() < labels["timestamp"].min()


def test_an_event_before_the_lookback_is_excluded():
    window = RankingWindow(
        name="probe",
        cutoff=pd.Timestamp("2025-03-01"),
        label_end=pd.Timestamp("2025-04-01"),
        lookback=pd.Timedelta(days=30),
    )
    interactions = pd.DataFrame(
        {
            "user_id": [1, 1],
            "item_id": [10, 11],
            "timestamp": pd.to_datetime(["2024-12-01", "2025-02-15"]),
            "label": [0, 0],
        }
    )

    history = window.history(interactions)

    assert list(history["item_id"]) == [11]

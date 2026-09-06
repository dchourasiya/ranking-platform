"""
Tests for the candidate combiner.

The combiner's job is narrow and worth protecting precisely: union the sources,
deduplicate on (user_id, item_id), and lose nothing about where each candidate
came from. It must not blend raw scores, because scores from different
strategies are not comparable.
"""

import pandas as pd
import pytest

from ranking_platform.candidates.combine import (
    BEST_RANK,
    COMBINED_COLUMNS,
    N_SOURCES,
    SOURCES_COLUMN,
    combine_candidates,
    empty_combined,
)
from ranking_platform.candidates.schema import (
    SOURCE_POPULARITY,
    SOURCE_PREFERRED_CATEGORY,
    SOURCE_USER_HISTORY,
    empty_candidates,
)


def candidates(source, rows):
    """Build a valid candidate frame from (user_id, item_id, rank) tuples."""
    return pd.DataFrame(
        {
            "user_id": [r[0] for r in rows],
            "item_id": [r[1] for r in rows],
            "source": source,
            "raw_score": [float(len(rows) - i) for i in range(len(rows))],
            "source_rank": [r[2] for r in rows],
        }
    )


@pytest.fixture
def popularity():
    return candidates(SOURCE_POPULARITY, [(1, 10, 1), (1, 11, 2), (1, 12, 3)])


@pytest.fixture
def category():
    return candidates(SOURCE_PREFERRED_CATEGORY, [(1, 11, 1), (1, 20, 2)])


@pytest.fixture
def history():
    return candidates(SOURCE_USER_HISTORY, [(1, 10, 1), (1, 30, 2)])


# --------------------------------------------------------------------------
# Union and deduplication
# --------------------------------------------------------------------------


def test_combining_deduplicates_on_user_and_item(popularity, category, history):
    combined = combine_candidates([popularity, category, history])

    assert len(combined) == 5  # items 10, 11, 12, 20, 30
    assert not combined.duplicated(["user_id", "item_id"]).any()


def test_combined_items_are_the_union_of_the_sources(popularity, category, history):
    combined = combine_candidates([popularity, category, history])

    expected = (
        set(popularity["item_id"]) | set(category["item_id"]) | set(history["item_id"])
    )
    assert set(combined["item_id"]) == expected


def test_combined_frame_has_the_agreed_columns(popularity, category):
    combined = combine_candidates([popularity, category])

    assert list(combined.columns) == COMBINED_COLUMNS
    assert combined["n_sources"].dtype == "int64"
    assert combined["best_rank"].dtype == "int64"


# --------------------------------------------------------------------------
# Provenance is preserved
# --------------------------------------------------------------------------


def test_multi_source_items_record_every_source(popularity, category, history):
    combined = combine_candidates([popularity, category, history]).set_index("item_id")

    assert combined.loc[10, SOURCES_COLUMN] == "popularity+user_history"
    assert combined.loc[11, SOURCES_COLUMN] == "popularity+preferred_category"
    assert combined.loc[12, SOURCES_COLUMN] == "popularity"


def test_source_counts_are_correct(popularity, category, history):
    combined = combine_candidates([popularity, category, history]).set_index("item_id")

    assert combined.loc[10, N_SOURCES] == 2
    assert combined.loc[11, N_SOURCES] == 2
    assert combined.loc[12, N_SOURCES] == 1
    assert combined.loc[20, N_SOURCES] == 1
    assert combined.loc[30, N_SOURCES] == 1


def test_best_rank_is_the_minimum_across_sources(popularity, category, history):
    combined = combine_candidates([popularity, category, history]).set_index("item_id")

    # item 11 is rank 2 in popularity but rank 1 in preferred_category
    assert combined.loc[11, BEST_RANK] == 1
    # item 10 is rank 1 in both
    assert combined.loc[10, BEST_RANK] == 1
    # item 20 only appears in preferred_category at rank 2
    assert combined.loc[20, BEST_RANK] == 2


def test_source_names_are_sorted_for_stability():
    """Provenance strings must not depend on the order frames were passed in."""
    first = candidates(SOURCE_USER_HISTORY, [(1, 10, 1)])
    second = candidates(SOURCE_POPULARITY, [(1, 10, 1)])

    forwards = combine_candidates([first, second])
    backwards = combine_candidates([second, first])

    assert forwards.loc[0, SOURCES_COLUMN] == "popularity+user_history"
    assert forwards.equals(backwards)


def test_the_same_source_split_across_frames_counts_once():
    """
    n_sources must count *distinct sources*, not rows. If one strategy's
    candidates arrive in two batches, the item was still found by one source,
    and counting rows would overstate how much corroboration it has.
    """
    first_batch = candidates(SOURCE_POPULARITY, [(1, 10, 1)])
    second_batch = candidates(SOURCE_POPULARITY, [(1, 10, 1)])

    combined = combine_candidates([first_batch, second_batch])

    assert len(combined) == 1
    assert combined.loc[0, N_SOURCES] == 1
    assert combined.loc[0, SOURCES_COLUMN] == SOURCE_POPULARITY


def test_raw_scores_are_not_carried_through(popularity, category):
    """
    Scores from different strategies are not comparable, so the combiner must
    not present a single blended score that invites them to be compared.
    """
    combined = combine_candidates([popularity, category])

    assert "raw_score" not in combined.columns


# --------------------------------------------------------------------------
# Ordering
# --------------------------------------------------------------------------


def test_most_corroborated_candidates_come_first(popularity, category, history):
    combined = combine_candidates([popularity, category, history])

    assert list(combined[N_SOURCES]) == sorted(combined[N_SOURCES], reverse=True)


def test_ordering_is_deterministic(popularity, category, history):
    first = combine_candidates([popularity, category, history])
    second = combine_candidates([history, category, popularity])

    assert first.equals(second)


def test_users_are_kept_separate():
    first_user = candidates(SOURCE_POPULARITY, [(1, 10, 1), (1, 11, 2)])
    second_user = candidates(SOURCE_POPULARITY, [(2, 10, 1), (2, 12, 2)])

    combined = combine_candidates([first_user, second_user])

    assert set(combined[combined["user_id"] == 1]["item_id"]) == {10, 11}
    assert set(combined[combined["user_id"] == 2]["item_id"]) == {10, 12}
    assert list(combined["user_id"]) == sorted(combined["user_id"])


# --------------------------------------------------------------------------
# Edge cases
# --------------------------------------------------------------------------


def test_combining_nothing_returns_an_empty_frame():
    combined = combine_candidates([])

    assert combined.empty
    assert list(combined.columns) == COMBINED_COLUMNS


def test_empty_frames_are_ignored(popularity):
    combined = combine_candidates([popularity, empty_candidates()])

    assert len(combined) == len(popularity)


def test_a_single_source_passes_through_with_one_source_each(popularity):
    combined = combine_candidates([popularity])

    assert set(combined[N_SOURCES]) == {1}
    assert set(combined[SOURCES_COLUMN]) == {SOURCE_POPULARITY}


def test_empty_combined_helper_has_the_right_shape():
    frame = empty_combined()

    assert frame.empty
    assert list(frame.columns) == COMBINED_COLUMNS


def test_malformed_frames_are_rejected(popularity):
    with pytest.raises(ValueError):
        combine_candidates([popularity.drop(columns="source_rank")])


def test_repeated_user_item_source_rows_are_rejected():
    duplicated = candidates(SOURCE_POPULARITY, [(1, 10, 1), (1, 10, 2)])

    with pytest.raises(ValueError):
        combine_candidates([duplicated])


def test_non_contiguous_ranks_are_rejected():
    gapped = candidates(SOURCE_POPULARITY, [(1, 10, 1), (1, 11, 5)])

    with pytest.raises(ValueError):
        combine_candidates([gapped])

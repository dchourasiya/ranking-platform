"""
Tests for candidate-source membership and the retrieval pipeline.

The point of these tests is to pin down a decision that was made on evidence:
user_history is implemented, tested and measured, but is not in active
retrieval. Both halves of that need guarding - it must stay out of the default
pipeline, and it must remain available and working as a baseline.
"""

import pandas as pd
import pytest

from ranking_platform.candidates.combine import COMBINED_COLUMNS, SOURCE_SEPARATOR
from ranking_platform.candidates.pipeline import (
    ACTIVE_SOURCES,
    ALL_SOURCES,
    BASELINE_SOURCES,
    build_candidates,
    retrieve,
)
from ranking_platform.candidates.schema import (
    SOURCE_POPULARITY,
    SOURCE_PREFERRED_CATEGORY,
    SOURCE_USER_HISTORY,
    validate_candidates,
)


@pytest.fixture
def train():
    rows = [
        (1, 10, "2025-01-01"),
        (2, 10, "2025-01-02"),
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
def users():
    return pd.DataFrame(
        {"user_id": [1, 2], "preferred_category": ["electronics", "books"]}
    )


@pytest.fixture
def items():
    return pd.DataFrame(
        {
            "item_id": [10, 11, 12],
            "category": ["electronics", "books", "electronics"],
        }
    )


# --------------------------------------------------------------------------
# Membership
# --------------------------------------------------------------------------


def test_user_history_is_not_in_the_active_pipeline():
    assert SOURCE_USER_HISTORY not in ACTIVE_SOURCES


def test_active_pipeline_is_popularity_and_preferred_category():
    assert set(ACTIVE_SOURCES) == {SOURCE_POPULARITY, SOURCE_PREFERRED_CATEGORY}


def test_user_history_is_retained_as_a_baseline():
    """Removed from service, not deleted - the measurement stays available."""
    assert SOURCE_USER_HISTORY in BASELINE_SOURCES
    assert SOURCE_USER_HISTORY in ALL_SOURCES


def test_all_sources_is_active_plus_baseline():
    assert set(ALL_SOURCES) == set(ACTIVE_SOURCES) | set(BASELINE_SOURCES)


def test_active_and_baseline_do_not_overlap():
    assert not set(ACTIVE_SOURCES) & set(BASELINE_SOURCES)


# --------------------------------------------------------------------------
# build_candidates
# --------------------------------------------------------------------------


def test_build_candidates_defaults_to_active_sources(train, users, items):
    built = build_candidates(train, users, items, [1, 2], k=3)

    assert set(built) == set(ACTIVE_SOURCES)
    assert SOURCE_USER_HISTORY not in built


def test_build_candidates_can_include_baseline_sources(train, users, items):
    built = build_candidates(train, users, items, [1, 2], k=3, sources=ALL_SOURCES)

    assert set(built) == set(ALL_SOURCES)
    assert not built[SOURCE_USER_HISTORY].empty


def test_every_built_source_honours_the_shared_schema(train, users, items):
    built = build_candidates(train, users, items, [1, 2], k=3, sources=ALL_SOURCES)

    for source, frame in built.items():
        validate_candidates(frame, expected_source=source)


def test_unknown_source_is_rejected(train, users, items):
    with pytest.raises(ValueError, match="Unknown candidate source"):
        build_candidates(train, users, items, [1], k=3, sources=("nonexistent",))


def test_build_candidates_deduplicates_requested_users(train, users, items):
    built = build_candidates(train, users, items, [1, 1, 2], k=3)

    for frame in built.values():
        assert set(frame["user_id"]) <= {1, 2}


# --------------------------------------------------------------------------
# retrieve
# --------------------------------------------------------------------------


def test_retrieve_returns_a_combined_frame(train, users, items):
    combined = retrieve(train, users, items, [1, 2], k=3)

    assert list(combined.columns) == COMBINED_COLUMNS


def test_retrieve_deduplicates_user_item_pairs(train, users, items):
    combined = retrieve(train, users, items, [1, 2], k=3)

    assert not combined.duplicated(["user_id", "item_id"]).any()


def test_retrieve_never_carries_user_history_provenance_by_default(
    train, users, items
):
    combined = retrieve(train, users, items, [1, 2], k=3)

    all_sources = {
        source
        for entry in combined["sources"]
        for source in entry.split(SOURCE_SEPARATOR)
    }
    assert SOURCE_USER_HISTORY not in all_sources


def test_retrieve_can_still_run_the_full_source_set(train, users, items):
    combined = retrieve(train, users, items, [1, 2], k=3, sources=ALL_SOURCES)

    all_sources = {
        source
        for entry in combined["sources"]
        for source in entry.split(SOURCE_SEPARATOR)
    }
    assert SOURCE_USER_HISTORY in all_sources


def test_active_pipeline_retrieves_no_more_than_the_full_set(train, users, items):
    """Dropping a source can only shrink the candidate set, never grow it."""
    active = retrieve(train, users, items, [1, 2], k=3)
    everything = retrieve(train, users, items, [1, 2], k=3, sources=ALL_SOURCES)

    assert len(active) <= len(everything)


def test_retrieve_is_deterministic(train, users, items):
    assert retrieve(train, users, items, [1, 2], k=3).equals(
        retrieve(train, users, items, [1, 2], k=3)
    )

"""
Tests for the synthetic data generator.

The property that matters most here is determinism. If the same seed does not
produce the same data, then "the model improved" and "I drew a luckier sample"
become indistinguishable, and every experiment result is unreliable.

Small table sizes are used deliberately: these tests assert structural
properties, not statistical ones, so there is no reason to pay for 10,000 rows.
"""

import duckdb
import pytest

from ranking_platform.ingestion.generate_synthetic import (
    generate_interactions,
    generate_items,
    generate_users,
    save_to_duckdb,
)

LABEL_BY_TYPE = {"view": 0, "click": 1, "purchase": 2}


@pytest.fixture
def users():
    return generate_users(n_users=30)


@pytest.fixture
def items():
    return generate_items(n_items=25)


@pytest.fixture
def interactions(users, items):
    return generate_interactions(users, items, n_interactions=100)


# --------------------------------------------------------------------------
# Determinism
# --------------------------------------------------------------------------


def test_generate_users_is_deterministic():
    assert generate_users(n_users=30).equals(generate_users(n_users=30))


def test_generate_items_is_deterministic():
    assert generate_items(n_items=25).equals(generate_items(n_items=25))


def test_generate_interactions_is_deterministic(users, items):
    first = generate_interactions(users, items, n_interactions=100)
    second = generate_interactions(users, items, n_interactions=100)
    assert first.equals(second)


def test_different_seeds_produce_different_users():
    """
    Guards the opposite failure: if the seed argument were ignored, every table
    would be identical and the determinism tests above would pass vacuously.
    """
    assert not generate_users(n_users=30, seed=1).equals(
        generate_users(n_users=30, seed=2)
    )


def test_generators_do_not_share_random_state():
    """
    Regression test for the bug fixed in 71ea733.

    An earlier version kept a single module-level `rng`, so every call advanced
    shared state and generating users would silently change the items table.
    Each generator now seeds its own stream (SEED, SEED + 1, SEED + 2), so
    interleaved calls must not perturb one another.
    """
    baseline = generate_items(n_items=25)

    generate_users(n_users=999)  # would advance a shared generator
    generate_users(n_users=17)

    assert generate_items(n_items=25).equals(baseline)


def test_repeated_calls_do_not_drift():
    """The specific symptom of the old bug: call 1 and call 2 disagreeing."""
    first = generate_users(n_users=30)
    for _ in range(3):
        assert generate_users(n_users=30).equals(first)


# --------------------------------------------------------------------------
# Shape and schema
# --------------------------------------------------------------------------


def test_users_shape_and_columns(users):
    assert len(users) == 30
    assert list(users.columns) == [
        "user_id",
        "age",
        "location",
        "activity_count",
        "preferred_category",
    ]


def test_items_shape_and_columns(items):
    assert len(items) == 25
    assert list(items.columns) == [
        "item_id",
        "category",
        "quality_score",
        "popularity",
        "price",
    ]


def test_interactions_shape_and_columns(interactions):
    assert len(interactions) == 100
    assert list(interactions.columns) == [
        "user_id",
        "item_id",
        "timestamp",
        "interaction_type",
        "label",
    ]


# --------------------------------------------------------------------------
# Value ranges - the same rules validate_data.py enforces in SQL
# --------------------------------------------------------------------------


def test_user_ids_are_unique(users):
    assert users["user_id"].is_unique


def test_item_ids_are_unique(items):
    assert items["item_id"].is_unique


def test_no_missing_values(users, items, interactions):
    assert not users.isnull().to_numpy().any()
    assert not items.isnull().to_numpy().any()
    assert not interactions.isnull().to_numpy().any()


def test_user_ages_within_range(users):
    assert users["age"].between(18, 65).all()


def test_activity_counts_are_non_negative(users):
    assert (users["activity_count"] >= 0).all()


def test_quality_scores_within_range(items):
    assert items["quality_score"].between(0, 1).all()


def test_prices_are_positive(items):
    assert (items["price"] > 0).all()


# --------------------------------------------------------------------------
# Interaction semantics
# --------------------------------------------------------------------------


@pytest.mark.parametrize("interaction_type, expected_label", LABEL_BY_TYPE.items())
def test_labels_match_interaction_types(
    interactions, interaction_type, expected_label
):
    subset = interactions[interactions["interaction_type"] == interaction_type]
    assert (subset["label"] == expected_label).all()


def test_only_known_interaction_types(interactions):
    assert set(interactions["interaction_type"]) <= set(LABEL_BY_TYPE)


def test_interactions_reference_existing_entities(users, items, interactions):
    assert interactions["user_id"].isin(users["user_id"]).all()
    assert interactions["item_id"].isin(items["item_id"]).all()


def test_interactions_are_sorted_by_timestamp(interactions):
    assert interactions["timestamp"].is_monotonic_increasing


def test_interactions_index_is_reset(interactions):
    """sort_values leaves a shuffled index unless reset; downstream joins care."""
    assert list(interactions.index) == list(range(len(interactions)))


# --------------------------------------------------------------------------
# Persistence
# --------------------------------------------------------------------------


def test_save_to_duckdb_round_trip(tmp_path, users, items, interactions):
    db_path = tmp_path / "round_trip.duckdb"

    save_to_duckdb(users, items, interactions, db_path=str(db_path))

    assert db_path.exists()

    with duckdb.connect(str(db_path), read_only=True) as con:
        assert con.execute("SELECT COUNT(*) FROM users").fetchone()[0] == len(users)
        assert con.execute("SELECT COUNT(*) FROM items").fetchone()[0] == len(items)
        assert con.execute("SELECT COUNT(*) FROM interactions").fetchone()[0] == len(
            interactions
        )


def test_save_to_duckdb_is_idempotent(tmp_path, users, items, interactions):
    """CREATE OR REPLACE means re-running must overwrite, never append."""
    db_path = tmp_path / "idempotent.duckdb"

    save_to_duckdb(users, items, interactions, db_path=str(db_path))
    save_to_duckdb(users, items, interactions, db_path=str(db_path))

    with duckdb.connect(str(db_path), read_only=True) as con:
        assert con.execute("SELECT COUNT(*) FROM users").fetchone()[0] == len(users)


def test_save_to_duckdb_creates_missing_parent_directory(
    tmp_path, users, items, interactions
):
    db_path = tmp_path / "nested" / "dirs" / "created.duckdb"

    save_to_duckdb(users, items, interactions, db_path=str(db_path))

    assert db_path.exists()

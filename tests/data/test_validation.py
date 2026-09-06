"""
Tests for the data-quality checks.

These are behavioural tests: they build a small valid database, break exactly
one rule, and assert that validation notices. Each case also asserts on the
specific failure message, so a test cannot pass merely because some *other*
check happened to fire.

Every database is built under tmp_path, so nothing here touches
data/ranking.duckdb.
"""

import duckdb
import pytest

from ranking_platform.ingestion.generate_synthetic import (
    generate_interactions,
    generate_items,
    generate_users,
    save_to_duckdb,
)
from ranking_platform.validation.validate_data import validate_data


@pytest.fixture
def clean_db(tmp_path):
    """A small, valid database - the baseline every violation starts from."""
    users = generate_users(n_users=20)
    items = generate_items(n_items=15)
    interactions = generate_interactions(users, items, n_interactions=60)

    db_path = tmp_path / "ranking.duckdb"
    save_to_duckdb(users, items, interactions, db_path=str(db_path))

    return db_path


def corrupt(db_path, sql: str) -> None:
    """Apply one deliberate violation, closing the connection before validating."""
    with duckdb.connect(str(db_path)) as con:
        con.execute(sql)


# One violation per check in validate_data(), paired with the message it must
# produce. Ordered to match the checks as they appear in the module.
VIOLATIONS = [
    (
        "duplicate_user_id",
        "INSERT INTO users SELECT * FROM users LIMIT 1",
        "duplicate user_id",
    ),
    (
        "duplicate_item_id",
        "INSERT INTO items SELECT * FROM items LIMIT 1",
        "duplicate item_id",
    ),
    (
        "null_in_users",
        "UPDATE users SET location = NULL WHERE user_id = 0",
        "users with missing values",
    ),
    (
        "null_in_items",
        "UPDATE items SET category = NULL WHERE item_id = 0",
        "items with missing values",
    ),
    (
        "null_in_interactions",
        "UPDATE interactions SET timestamp = NULL WHERE rowid = 0",
        "interactions with missing values",
    ),
    (
        "orphan_user_id",
        "UPDATE interactions SET user_id = 999999 WHERE rowid = 0",
        "unknown user_id",
    ),
    (
        "orphan_item_id",
        "UPDATE interactions SET item_id = 999999 WHERE rowid = 0",
        "unknown item_id",
    ),
    (
        "quality_score_above_one",
        "UPDATE items SET quality_score = 1.5 WHERE item_id = 0",
        "invalid quality_score",
    ),
    (
        "quality_score_below_zero",
        "UPDATE items SET quality_score = -0.1 WHERE item_id = 0",
        "invalid quality_score",
    ),
    (
        "zero_price",
        "UPDATE items SET price = 0 WHERE item_id = 0",
        "invalid price",
    ),
    (
        "negative_price",
        "UPDATE items SET price = -1 WHERE item_id = 0",
        "invalid price",
    ),
    (
        "label_out_of_range",
        "UPDATE interactions SET label = 7 WHERE rowid = 0",
        "invalid interaction labels",
    ),
    (
        "type_label_mismatch",
        "UPDATE interactions SET interaction_type = 'click', label = 0 WHERE rowid = 0",
        "interaction type/label mismatches",
    ),
    (
        "unknown_interaction_type",
        "UPDATE interactions SET interaction_type = 'wishlist' WHERE rowid = 0",
        "interaction type/label mismatches",
    ),
    (
        "age_below_minimum",
        "UPDATE users SET age = 10 WHERE user_id = 0",
        "invalid user ages",
    ),
    (
        "age_above_maximum",
        "UPDATE users SET age = 99 WHERE user_id = 0",
        "invalid user ages",
    ),
]


# --------------------------------------------------------------------------
# Baseline
# --------------------------------------------------------------------------


def test_clean_database_passes(clean_db):
    assert validate_data(str(clean_db)) is True


def test_clean_database_reports_all_checks_passing(clean_db, capsys):
    validate_data(str(clean_db))
    output = capsys.readouterr().out

    assert "FAIL" not in output
    assert "12/12 checks passed." in output


# --------------------------------------------------------------------------
# One deliberate violation per rule
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "corruption_sql, expected_message",
    [(sql, message) for _, sql, message in VIOLATIONS],
    ids=[name for name, _, _ in VIOLATIONS],
)
def test_violation_is_caught(clean_db, capsys, corruption_sql, expected_message):
    corrupt(clean_db, corruption_sql)

    result = validate_data(str(clean_db))
    output = capsys.readouterr().out

    assert result is False
    assert "FAIL: Found" in output
    assert expected_message in output


def test_violation_count_is_reported(clean_db, capsys):
    """The summary line must reflect that not every check passed."""
    corrupt(clean_db, "UPDATE users SET age = 10 WHERE user_id = 0")

    validate_data(str(clean_db))
    output = capsys.readouterr().out

    assert "11/12 checks passed." in output


def test_all_checks_run_even_after_a_failure(clean_db, capsys):
    """A failing check must not short-circuit the rest of the suite."""
    corrupt(clean_db, "UPDATE users SET age = 10 WHERE user_id = 0")

    validate_data(str(clean_db))
    output = capsys.readouterr().out

    assert output.count("PASS:") + output.count("FAIL:") == 12


# --------------------------------------------------------------------------
# Preconditions
# --------------------------------------------------------------------------


def test_missing_database_fails(tmp_path):
    assert validate_data(str(tmp_path / "absent.duckdb")) is False


def test_missing_database_creates_no_file(tmp_path):
    """
    A writable duckdb.connect() on a missing path silently creates an empty
    database. Validation must not leave that stray file behind, because it
    would mask the real problem on every subsequent run.
    """
    missing = tmp_path / "absent.duckdb"

    validate_data(str(missing))

    assert not missing.exists()


def test_missing_database_message_is_actionable(tmp_path, capsys):
    validate_data(str(tmp_path / "absent.duckdb"))
    output = capsys.readouterr().out

    assert "No database found" in output
    assert "ranking_platform.ingestion.generate_synthetic" in output


def test_missing_required_tables_fails(tmp_path):
    db_path = tmp_path / "partial.duckdb"
    with duckdb.connect(str(db_path)) as con:
        con.execute("CREATE TABLE users (user_id BIGINT)")

    assert validate_data(str(db_path)) is False


def test_missing_required_tables_are_named(tmp_path, capsys):
    db_path = tmp_path / "partial.duckdb"
    with duckdb.connect(str(db_path)) as con:
        con.execute("CREATE TABLE users (user_id BIGINT)")

    validate_data(str(db_path))
    output = capsys.readouterr().out

    assert "items" in output
    assert "interactions" in output


# --------------------------------------------------------------------------
# Validation must never mutate what it inspects
# --------------------------------------------------------------------------


def test_validation_does_not_modify_the_database(clean_db):
    before = clean_db.read_bytes()

    validate_data(str(clean_db))

    assert clean_db.read_bytes() == before

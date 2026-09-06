"""
Runs data-quality checks against the ranking database.

Every check is a query that counts bad rows and is expected to return 0.
This is the same pattern dbt tests and Great Expectations use: instead of
asserting what the data *is*, we assert that nothing violates our rules.

Exits 0 if every check passes, 1 otherwise, so schedulers and CI can gate
downstream work on the result.
"""

import sys
from pathlib import Path

import duckdb

DB_PATH = "data/ranking.duckdb"

REQUIRED_TABLES = ("users", "items", "interactions")

GENERATE_HINT = "    uv run python -m ranking_platform.ingestion.generate_synthetic"


def run_check(
    con: duckdb.DuckDBPyConnection,
    query: str,
    pass_message: str,
    fail_message: str,
) -> bool:
    """Run a validation query and print whether it passed."""
    invalid_count = con.execute(query).fetchone()[0]

    if invalid_count == 0:
        print(f"PASS: {pass_message}")
        return True

    print(f"FAIL: {fail_message.format(count=invalid_count)}")
    return False


def validate_data(db_path: str = DB_PATH) -> bool:
    """
    Run all data-quality checks against the ranking database.

    Returns True only if every check passes. Missing database files and
    missing tables are treated as failures rather than crashes, because
    the usual cause is simply that the generator has not been run yet.
    """
    if not Path(db_path).exists():
        print(f"FAIL: No database found at {db_path}.")
        print("Generate it first:")
        print(GENERATE_HINT)
        return False

    # read_only matters twice over: validation must never mutate the data it
    # inspects, and a writable connect() to a missing path would silently
    # create an empty database instead of failing.
    with duckdb.connect(db_path, read_only=True) as con:
        existing_tables = {row[0] for row in con.execute("SHOW TABLES").fetchall()}
        missing_tables = [t for t in REQUIRED_TABLES if t not in existing_tables]

        if missing_tables:
            print(f"FAIL: {db_path} is missing table(s): {', '.join(missing_tables)}.")
            print("Regenerate the database with:")
            print(GENERATE_HINT)
            return False

        results = [
            run_check(
                con,
                """
                SELECT COUNT(*)
                FROM (
                    SELECT user_id
                    FROM users
                    GROUP BY user_id
                    HAVING COUNT(*) > 1
                )
                """,
                "All user_id values are unique.",
                "Found {count} duplicate user_id values.",
            ),
            run_check(
                con,
                """
                SELECT COUNT(*)
                FROM (
                    SELECT item_id
                    FROM items
                    GROUP BY item_id
                    HAVING COUNT(*) > 1
                )
                """,
                "All item_id values are unique.",
                "Found {count} duplicate item_id values.",
            ),
            run_check(
                con,
                """
                SELECT COUNT(*)
                FROM users
                WHERE user_id IS NULL
                   OR age IS NULL
                   OR location IS NULL
                   OR activity_count IS NULL
                   OR preferred_category IS NULL
                """,
                "Users table has no missing values.",
                "Found {count} users with missing values.",
            ),
            run_check(
                con,
                """
                SELECT COUNT(*)
                FROM items
                WHERE item_id IS NULL
                   OR category IS NULL
                   OR quality_score IS NULL
                   OR popularity IS NULL
                   OR price IS NULL
                """,
                "Items table has no missing values.",
                "Found {count} items with missing values.",
            ),
            run_check(
                con,
                """
                SELECT COUNT(*)
                FROM interactions
                WHERE user_id IS NULL
                   OR item_id IS NULL
                   OR timestamp IS NULL
                   OR interaction_type IS NULL
                   OR label IS NULL
                """,
                "Interactions table has no missing values.",
                "Found {count} interactions with missing values.",
            ),
            run_check(
                con,
                """
                SELECT COUNT(*)
                FROM interactions i
                LEFT JOIN users u
                    ON i.user_id = u.user_id
                WHERE u.user_id IS NULL
                """,
                "All interaction user_id values exist in the users table.",
                "Found {count} interactions with unknown user_id values.",
            ),
            run_check(
                con,
                """
                SELECT COUNT(*)
                FROM interactions i
                LEFT JOIN items it
                    ON i.item_id = it.item_id
                WHERE it.item_id IS NULL
                """,
                "All interaction item_id values exist in the items table.",
                "Found {count} interactions with unknown item_id values.",
            ),
            run_check(
                con,
                """
                SELECT COUNT(*)
                FROM items
                WHERE quality_score < 0
                   OR quality_score > 1
                """,
                "All quality_score values are between 0 and 1.",
                "Found {count} invalid quality_score values.",
            ),
            run_check(
                con,
                """
                SELECT COUNT(*)
                FROM items
                WHERE price <= 0
                """,
                "All price values are greater than 0.",
                "Found {count} invalid price values.",
            ),
            run_check(
                con,
                """
                SELECT COUNT(*)
                FROM interactions
                WHERE label NOT IN (0, 1, 2)
                """,
                "All interaction labels are valid.",
                "Found {count} invalid interaction labels.",
            ),
            run_check(
                con,
                """
                SELECT COUNT(*)
                FROM interactions
                WHERE (interaction_type = 'view' AND label != 0)
                   OR (interaction_type = 'click' AND label != 1)
                   OR (interaction_type = 'purchase' AND label != 2)
                   OR interaction_type NOT IN ('view', 'click', 'purchase')
                """,
                "All interaction types match their labels.",
                "Found {count} interaction type/label mismatches.",
            ),
            run_check(
                con,
                """
                SELECT COUNT(*)
                FROM users
                WHERE age < 18
                   OR age > 65
                """,
                "All user ages are between 18 and 65.",
                "Found {count} invalid user ages.",
            ),
        ]

    passed = sum(results)
    total = len(results)
    print(f"\n{passed}/{total} checks passed.")

    return all(results)


if __name__ == "__main__":
    sys.exit(0 if validate_data() else 1)

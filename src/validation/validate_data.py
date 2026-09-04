import duckdb

DB_PATH = "data/ranking.duckdb"

with duckdb.connect(DB_PATH) as con:
    duplicate_users = con.execute("""
        SELECT COUNT(*)
        FROM (
            SELECT user_id
            FROM users
            GROUP BY user_id
            HAVING COUNT(*) > 1
        )
    """).fetchone()[0]

if duplicate_users == 0:
    print("PASS: All user_id values are unique.")
else:
    print(f"FAIL: Found {duplicate_users} duplicate user_id values.")

with duckdb.connect(DB_PATH) as con:
    duplicate_items = con.execute("""
        SELECT COUNT(*)
        FROM (
            SELECT item_id
            FROM items
            GROUP BY item_id
            HAVING COUNT(*) > 1
        )
    """).fetchone()[0]

if duplicate_items == 0:
    print("PASS: All item_id values are unique.")
else:
    print(f"FAIL: Found {duplicate_items} duplicate item_id values.")

with duckdb.connect(DB_PATH) as con:
    users_with_missing_values = con.execute("""
        SELECT COUNT(*)
        FROM users
        WHERE user_id IS NULL
           OR age IS NULL
           OR location IS NULL
           OR activity_count IS NULL
           OR preferred_category IS NULL
    """).fetchone()[0]

if users_with_missing_values == 0:
    print("PASS: Users table has no missing values.")
else:
    print(f"FAIL: Found {users_with_missing_values} users with missing values.")

with duckdb.connect(DB_PATH) as con:
    items_with_missing_values = con.execute("""
        SELECT COUNT(*)
        FROM items
        WHERE item_id IS NULL
           OR category IS NULL
           OR quality_score IS NULL
           OR popularity IS NULL
           OR price IS NULL
    """).fetchone()[0]

if items_with_missing_values == 0:
    print("PASS: Items table has no missing values.")
else:
    print(f"FAIL: Found {items_with_missing_values} items with missing values.")

with duckdb.connect(DB_PATH) as con:
    interactions_with_missing_values = con.execute("""
        SELECT COUNT(*)
        FROM interactions
        WHERE user_id IS NULL
           OR item_id IS NULL
           OR timestamp IS NULL
           OR interaction_type IS NULL
           OR label IS NULL
    """).fetchone()[0]

if interactions_with_missing_values == 0:
    print("PASS: Interactions table has no missing values.")
else:
    print(f"FAIL: Found {interactions_with_missing_values} interactions with missing values.")

with duckdb.connect(DB_PATH) as con:
    orphan_user_ids = con.execute("""
        SELECT COUNT(*)
        FROM interactions i
        LEFT JOIN users u
            ON i.user_id = u.user_id
        WHERE u.user_id IS NULL
    """).fetchone()[0]

if orphan_user_ids == 0:
    print("PASS: All interaction user_id values exist in the users table.")
else:
    print(f"FAIL: Found {orphan_user_ids} interactions with unknown user_id values.")

with duckdb.connect(DB_PATH) as con:
    orphan_item_ids = con.execute("""
        SELECT COUNT(*)
        FROM interactions i
        LEFT JOIN items it
            ON i.item_id = it.item_id
        WHERE it.item_id IS NULL
    """).fetchone()[0]

if orphan_item_ids == 0:
    print("PASS: All interaction item_id values exist in the items table.")
else:
    print(f"FAIL: Found {orphan_item_ids} interactions with unknown item_id values.")

with duckdb.connect(DB_PATH) as con:
    invalid_quality_scores = con.execute("""
        SELECT COUNT(*)
        FROM items
        WHERE quality_score < 0
           OR quality_score > 1
    """).fetchone()[0]

if invalid_quality_scores == 0:
    print("PASS: All quality_score values are between 0 and 1.")
else:
    print(f"FAIL: Found {invalid_quality_scores} invalid quality_score values.")

with duckdb.connect(DB_PATH) as con:
    invalid_prices = con.execute("""
        SELECT COUNT(*)
        FROM items
        WHERE price <= 0
    """).fetchone()[0]

if invalid_prices == 0:
    print("PASS: All price values are greater than 0.")
else:
    print(f"FAIL: Found {invalid_prices} invalid price values.")

with duckdb.connect(DB_PATH) as con:
    invalid_labels = con.execute("""
        SELECT COUNT(*)
        FROM interactions
        WHERE label NOT IN (0, 1, 2)
    """).fetchone()[0]

if invalid_labels == 0:
    print("PASS: All interaction labels are valid.")
else:
    print(f"FAIL: Found {invalid_labels} invalid interaction labels.")

with duckdb.connect(DB_PATH) as con:
    mismatched_interactions = con.execute("""
        SELECT COUNT(*)
        FROM interactions
        WHERE (interaction_type = 'view' AND label != 0)
           OR (interaction_type = 'click' AND label != 1)
           OR (interaction_type = 'purchase' AND label != 2)
           OR interaction_type NOT IN ('view', 'click', 'purchase')
    """).fetchone()[0]

if mismatched_interactions == 0:
    print("PASS: All interaction types match their labels.")
else:
    print(f"FAIL: Found {mismatched_interactions} interaction type/label mismatches.")

with duckdb.connect(DB_PATH) as con:
    invalid_ages = con.execute("""
        SELECT COUNT(*)
        FROM users
        WHERE age < 18
           OR age > 65
    """).fetchone()[0]

if invalid_ages == 0:
    print("PASS: All user ages are between 18 and 65.")
else:
    print(f"FAIL: Found {invalid_ages} invalid user ages.")

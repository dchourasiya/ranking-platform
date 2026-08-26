"""
Generates a small, deterministic synthetic dataset for the ranking platform.

Produces three tables:
- users:        user_id, age, location, activity_count, preferred_category
- items:        item_id, category, quality_score, popularity, price
- interactions: user_id, item_id, timestamp, interaction_type, label

Everything is seeded, so re-running this script produces identical output.
This matters because we need to be able to reproduce experiments exactly.
"""

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

SEED = 42

def generate_users(n_users: int = 500, seed: int = SEED) -> pd.DataFrame:
    """
    Create a synthetic users table.

    Columns:
        user_id: unique identifier, 0 to n_users - 1
        age: integer, roughly 18 to 65
        location: one of a small set of city codes
        activity_count: how many times this user has interacted historically
        preferred_category: the item category this user tends to favor

    Using a fixed rng means the same n_users always produces the same table.
    """
    rng = np.random.default_rng(seed)

    locations = ["NYC", "SF", "CHI", "AUS", "BOS"]
    categories = ["electronics", "books", "clothing", "home", "sports"]

    user_ids = np.arange(n_users)
    ages = rng.integers(18, 66, size=n_users)
    location = rng.choice(locations, size=n_users)
    activity_count = rng.poisson(lam=10, size=n_users)
    preferred_category = rng.choice(categories, size=n_users)

    return pd.DataFrame({
        "user_id": user_ids,
        "age": ages,
        "location": location,
        "activity_count": activity_count,
        "preferred_category": preferred_category,
    })


def generate_items(n_items: int = 1000, seed: int = SEED + 1) -> pd.DataFrame:
    """
    Create a deterministic synthetic items table.

    Columns:
        item_id: unique identifier, 0 to n_items - 1
        category: item category
        quality_score: continuous score between 0 and 1
        popularity: historical popularity count
        price: item price in dollars
    """
    rng = np.random.default_rng(seed)

    categories = ["electronics", "books", "clothing", "home", "sports"]

    item_ids = np.arange(n_items)
    category = rng.choice(categories, size=n_items)
    quality_score = rng.uniform(0.2, 1.0, size=n_items).round(3)
    popularity = rng.poisson(lam=50, size=n_items)
    price = rng.lognormal(mean=3.5, sigma=0.8, size=n_items).round(2)

    return pd.DataFrame({
        "item_id": item_ids,
        "category": category,
        "quality_score": quality_score,
        "popularity": popularity,
        "price": price,
    })


def generate_interactions(
    users: pd.DataFrame,
    items: pd.DataFrame,
    n_interactions: int = 10000,
    seed: int = SEED + 2,
) -> pd.DataFrame:
    """
    Create deterministic user-item interactions for ranking experiments.

    Users are more likely to interact with:
    - items in their preferred category
    - higher-quality items
    - more popular items

    Relevance labels:
        0 = view
        1 = click
        2 = purchase
    """
    rng = np.random.default_rng(seed)

    user_weights = users["activity_count"].to_numpy(dtype=float) + 1.0
    user_weights /= user_weights.sum()

    popularity = items["popularity"].to_numpy(dtype=float)
    popularity_norm = popularity / max(popularity.max(), 1.0)

    quality = items["quality_score"].to_numpy(dtype=float)
    item_categories = items["category"].to_numpy()

    records = []

    start_time = pd.Timestamp("2025-01-01")

    for _ in range(n_interactions):
        user_idx = rng.choice(len(users), p=user_weights)
        user = users.iloc[user_idx]

        category_match = (
            item_categories == user["preferred_category"]
        ).astype(float)

        item_weights = (
            1.0
            + 2.5 * category_match
            + 1.0 * quality
            + 0.75 * popularity_norm
        )

        item_weights /= item_weights.sum()

        item_idx = rng.choice(len(items), p=item_weights)
        item = items.iloc[item_idx]

        match = float(
            item["category"] == user["preferred_category"]
        )

        engagement_score = (
            0.45 * match
            + 0.35 * float(item["quality_score"])
            + 0.20 * float(popularity_norm[item_idx])
        )

        purchase_probability = 0.02 + 0.10 * engagement_score
        click_probability = 0.15 + 0.30 * engagement_score

        draw = rng.random()

        if draw < purchase_probability:
            interaction_type = "purchase"
            label = 2
        elif draw < purchase_probability + click_probability:
            interaction_type = "click"
            label = 1
        else:
            interaction_type = "view"
            label = 0

        minute_offset = int(
            rng.integers(0, 180 * 24 * 60)
        )

        timestamp = start_time + pd.Timedelta(
            minutes=minute_offset
        )

        records.append(
            {
                "user_id": int(user["user_id"]),
                "item_id": int(item["item_id"]),
                "timestamp": timestamp,
                "interaction_type": interaction_type,
                "label": label,
            }
        )

    interactions = pd.DataFrame(records)

    return interactions.sort_values("timestamp").reset_index(drop=True)


def save_to_duckdb(
    users: pd.DataFrame,
    items: pd.DataFrame,
    interactions: pd.DataFrame,
    db_path: str = "data/ranking.duckdb",
) -> None:
    """
    Persist generated ranking data into DuckDB.
    """
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)

    with duckdb.connect(db_path) as con:
        con.register("users_df", users)
        con.register("items_df", items)
        con.register("interactions_df", interactions)

        con.execute(
            "CREATE OR REPLACE TABLE users AS SELECT * FROM users_df"
        )
        con.execute(
            "CREATE OR REPLACE TABLE items AS SELECT * FROM items_df"
        )
        con.execute(
            "CREATE OR REPLACE TABLE interactions AS SELECT * FROM interactions_df"
        )

    print(f"Saved DuckDB database to: {db_path}")


if __name__ == "__main__":
    users = generate_users()
    items = generate_items()
    interactions = generate_interactions(users, items)

    print("Users:")
    print(users.head())
    print(f"\nGenerated {len(users)} users.")

    print("\nItems:")
    print(items.head())
    print(f"\nGenerated {len(items)} items.")

    print("\nInteractions:")
    print(interactions.head())
    print(f"\nGenerated {len(interactions)} interactions.")

    print("\nInteraction distribution:")
    print(interactions["interaction_type"].value_counts())

    save_to_duckdb(users, items, interactions)

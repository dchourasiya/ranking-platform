"""
Generates a small, deterministic synthetic dataset for the ranking platform.

Produces three tables:
- users:        user_id, age, location, activity_count, preferred_category
- items:        item_id, category, quality_score, popularity, price
- interactions: user_id, item_id, timestamp, interaction_type, label

Everything is seeded, so re-running this script produces identical output.
This matters because we need to be able to reproduce experiments exactly.
"""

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


if __name__ == "__main__":
    users = generate_users()
    items = generate_items()

    print("Users:")
    print(users.head())
    print(f"\nGenerated {len(users)} users.")

    print("\nItems:")
    print(items.head())
    print(f"\nGenerated {len(items)} items.")

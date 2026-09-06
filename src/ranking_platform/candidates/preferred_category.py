"""
Preferred-category candidates: "what is popular inside the category this user
already likes?"

Personalised, but only by a static profile attribute - every user who prefers
`sports` receives an identical list. That makes it cheap, completely
explainable, and a useful middle point between global popularity and true
per-user personalisation.

It also has a hard ceiling worth understanding: a user's preferred category
holds only a fraction of the catalogue, so once every item in that category has
been retrieved, recall cannot improve no matter how large k grows. That plateau
is a real property of the strategy, not a bug, and Recall@K is exactly the
measurement that exposes it.

Items with no training interactions are still eligible; they simply rank last
with a score of zero, which keeps catalogue coverage honest.
"""

import pandas as pd

from ranking_platform.candidates.schema import (
    DEFAULT_K,
    ITEM_ID,
    RAW_SCORE,
    SOURCE_PREFERRED_CATEGORY,
    USER_ID,
    empty_candidates,
    finalize_candidates,
)

CATEGORY = "category"
PREFERRED_CATEGORY = "preferred_category"


def generate_preferred_category_candidates(
    train_interactions: pd.DataFrame,
    users: pd.DataFrame,
    items: pd.DataFrame,
    k: int = DEFAULT_K,
) -> pd.DataFrame:
    """
    Return the k most popular training items within each user's preferred
    category.

    raw_score is the item's training interaction count, so it is on the same
    scale as the popularity source - but it means something different, because
    the candidate set was filtered first. Rank 1 here is "most popular in
    sports", not "most popular overall".
    """
    if users.empty or items.empty:
        return empty_candidates()

    for column, frame_name, frame in (
        (PREFERRED_CATEGORY, "users", users),
        (CATEGORY, "items", items),
    ):
        if column not in frame.columns:
            raise KeyError(f"No {column!r} column in {frame_name}.")

    counts = (
        train_interactions.groupby(ITEM_ID).size().rename(RAW_SCORE).reset_index()
        if not train_interactions.empty
        else pd.DataFrame({ITEM_ID: [], RAW_SCORE: []})
    )

    scored_items = (
        items[[ITEM_ID, CATEGORY]]
        .merge(counts, on=ITEM_ID, how="left")
        .fillna({RAW_SCORE: 0.0})
    )

    frame = users[[USER_ID, PREFERRED_CATEGORY]].merge(
        scored_items,
        left_on=PREFERRED_CATEGORY,
        right_on=CATEGORY,
        how="inner",
    )

    return finalize_candidates(
        frame,
        source=SOURCE_PREFERRED_CATEGORY,
        sort_by=[RAW_SCORE, ITEM_ID],
        ascending=[False, True],
        k=k,
    )

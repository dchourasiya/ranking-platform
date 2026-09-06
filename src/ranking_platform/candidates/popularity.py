"""
Global popularity candidates: "what is popular with everyone?"

The list is identical for every user - there is no personalisation at all.
That is the point: popularity is the baseline every personalised strategy has
to beat. A recommender that cannot outperform "show everyone the same popular
items" is not earning its complexity.

Candidates are counted from the training split only. Counting over the whole
dataset would let an item's future popularity decide whether it was retrievable
in the past, which is leakage.
"""

from collections.abc import Iterable

import pandas as pd

from ranking_platform.candidates.schema import (
    DEFAULT_K,
    ITEM_ID,
    RAW_SCORE,
    SOURCE_POPULARITY,
    USER_ID,
    empty_candidates,
    finalize_candidates,
)


def generate_popularity_candidates(
    train_interactions: pd.DataFrame,
    user_ids: Iterable[int],
    k: int = DEFAULT_K,
) -> pd.DataFrame:
    """
    Return the k most-interacted-with training items, for every requested user.

    raw_score is the item's training interaction count. Ties are broken by
    ascending item_id so the list is stable.
    """
    unique_user_ids = sorted({int(user_id) for user_id in user_ids})

    if train_interactions.empty or not unique_user_ids:
        return empty_candidates()

    counts = (
        train_interactions.groupby(ITEM_ID)
        .size()
        .rename(RAW_SCORE)
        .reset_index()
        .sort_values([RAW_SCORE, ITEM_ID], ascending=[False, True])
        .head(k)
    )

    frame = counts.merge(
        pd.DataFrame({USER_ID: unique_user_ids}), how="cross"
    )

    return finalize_candidates(
        frame,
        source=SOURCE_POPULARITY,
        sort_by=[RAW_SCORE, ITEM_ID],
        ascending=[False, True],
        k=k,
    )

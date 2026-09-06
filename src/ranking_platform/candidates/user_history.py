"""
User-history candidates: "what has this specific user already touched?"

The only fully personalised source of the three - every user gets a different
list, drawn from their own training interactions. It models repeat
consumption, which is a large share of real traffic in domains like grocery,
music and video.

On this synthetic dataset it is expected to be weak, because the generator
samples items near-independently for each interaction, so users rarely return
to the same item. Measuring that weakness is the point: a strategy that
contributes little to retrieval may still be valuable later as a *feature*
("has this user seen this item before?"), and the only way to tell the
difference is to measure it rather than assume.

Ordering is by interaction count, then recency, then item_id. Because counts
are almost always 1 on this dataset, recency does most of the work in practice.
"""

from collections.abc import Iterable

import pandas as pd

from ranking_platform.candidates.schema import (
    DEFAULT_K,
    ITEM_ID,
    RAW_SCORE,
    SOURCE_USER_HISTORY,
    USER_ID,
    empty_candidates,
    finalize_candidates,
)

LAST_TIMESTAMP = "last_timestamp"
TIMESTAMP = "timestamp"


def generate_user_history_candidates(
    train_interactions: pd.DataFrame,
    user_ids: Iterable[int] | None = None,
    k: int = DEFAULT_K,
    timestamp_column: str = TIMESTAMP,
) -> pd.DataFrame:
    """
    Return each user's own training items, most repeated and most recent first.

    raw_score is how many times the user interacted with that item during
    training. Users with no training history simply produce no rows - they are
    the cold-start case that this source cannot serve.
    """
    if train_interactions.empty:
        return empty_candidates()

    if timestamp_column not in train_interactions.columns:
        raise KeyError(f"No {timestamp_column!r} column in train_interactions.")

    history = train_interactions
    if user_ids is not None:
        wanted = {int(user_id) for user_id in user_ids}
        history = history[history[USER_ID].isin(wanted)]

    if history.empty:
        return empty_candidates()

    aggregated = (
        history.groupby([USER_ID, ITEM_ID])
        .agg(**{
            RAW_SCORE: (ITEM_ID, "size"),
            LAST_TIMESTAMP: (timestamp_column, "max"),
        })
        .reset_index()
    )

    return finalize_candidates(
        aggregated,
        source=SOURCE_USER_HISTORY,
        sort_by=[RAW_SCORE, LAST_TIMESTAMP, ITEM_ID],
        ascending=[False, False, True],
        k=k,
    )

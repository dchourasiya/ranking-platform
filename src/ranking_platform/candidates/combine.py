"""
Union candidate frames from several strategies into one deduplicated set,
keeping a record of where each candidate came from.

Deduplication is on (user_id, item_id): the same item retrieved by two sources
is one candidate, not two. What must not be thrown away is *which* sources
found it. That agreement is the only cross-source signal available right now,
because raw_score is not comparable between strategies - a popularity count and
a category rank measure different things.

So the combiner deliberately does not blend, average, or threshold scores. It
reports:

    sources     which strategies proposed this item
    n_sources   how many of them agreed
    best_rank   the best position it achieved in any single source's list

Learning how to weigh sources against one another is the ranker's job in a
later step. Inventing a weighting here would bake in an arbitrary policy and
make the retrieval stage impossible to evaluate honestly.
"""

from collections.abc import Sequence

import pandas as pd

from ranking_platform.candidates.schema import (
    ITEM_ID,
    SOURCE,
    SOURCE_RANK,
    USER_ID,
    validate_candidates,
)

SOURCES_COLUMN = "sources"
N_SOURCES = "n_sources"
BEST_RANK = "best_rank"

COMBINED_COLUMNS = [USER_ID, ITEM_ID, SOURCES_COLUMN, N_SOURCES, BEST_RANK]

COMBINED_DTYPES = {
    USER_ID: "int64",
    ITEM_ID: "int64",
    SOURCES_COLUMN: "object",
    N_SOURCES: "int64",
    BEST_RANK: "int64",
}

SOURCE_SEPARATOR = "+"


def empty_combined() -> pd.DataFrame:
    """An empty combined frame with the correct columns and dtypes."""
    return pd.DataFrame({name: pd.Series(dtype=dtype)
                         for name, dtype in COMBINED_DTYPES.items()})


def combine_candidates(candidate_frames: Sequence[pd.DataFrame]) -> pd.DataFrame:
    """
    Union several per-source candidate frames, deduplicating on
    (user_id, item_id) while preserving provenance.

    Rows are ordered by user, then by how many sources agreed, then by best
    rank, then by item_id - so the most corroborated candidates surface first
    and the ordering is fully deterministic.
    """
    non_empty = [frame for frame in candidate_frames if not frame.empty]

    for frame in non_empty:
        validate_candidates(frame)

    if not non_empty:
        return empty_combined()

    stacked = pd.concat(non_empty, ignore_index=True)

    combined = (
        stacked.groupby([USER_ID, ITEM_ID])
        .agg(**{
            SOURCES_COLUMN: (
                SOURCE,
                lambda values: SOURCE_SEPARATOR.join(sorted(set(values))),
            ),
            N_SOURCES: (SOURCE, "nunique"),
            BEST_RANK: (SOURCE_RANK, "min"),
        })
        .reset_index()
    )

    return (
        combined.sort_values(
            [USER_ID, N_SOURCES, BEST_RANK, ITEM_ID],
            ascending=[True, False, True, True],
        )
        .reset_index(drop=True)[COMBINED_COLUMNS]
        .astype(COMBINED_DTYPES)
    )

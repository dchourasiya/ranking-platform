"""
The shared contract every candidate-generation strategy must honour.

Each strategy answers the same question in its own way - "which items should
we consider for this user?" - and returns the same five columns:

    user_id      who the candidate is for
    item_id      the candidate item
    source       which strategy produced it
    raw_score    that strategy's own score
    source_rank  1-based rank within (user_id, source)

raw_score is deliberately NOT comparable across sources. A popularity count of
16 and a category rank of 1 measure different things on different scales, and
averaging or thresholding them together would silently invent a ranking policy
that nobody chose. source_rank is the field that means the same thing
everywhere: position within this source's own list. Learning how to weigh the
sources against each other is the ranker's job, later.

finalize_candidates() is shared rather than reimplemented per strategy so that
truncation, tie-breaking and rank numbering are identical everywhere. Ties are
always broken deterministically, so the same inputs always produce the same
candidate lists.
"""

import pandas as pd

USER_ID = "user_id"
ITEM_ID = "item_id"
SOURCE = "source"
RAW_SCORE = "raw_score"
SOURCE_RANK = "source_rank"

CANDIDATE_COLUMNS = [USER_ID, ITEM_ID, SOURCE, RAW_SCORE, SOURCE_RANK]

CANDIDATE_DTYPES = {
    USER_ID: "int64",
    ITEM_ID: "int64",
    SOURCE: "object",
    RAW_SCORE: "float64",
    SOURCE_RANK: "int64",
}

SOURCE_POPULARITY = "popularity"
SOURCE_PREFERRED_CATEGORY = "preferred_category"
SOURCE_USER_HISTORY = "user_history"

SOURCES = (SOURCE_POPULARITY, SOURCE_PREFERRED_CATEGORY, SOURCE_USER_HISTORY)

DEFAULT_K = 100


def empty_candidates() -> pd.DataFrame:
    """An empty frame with the correct columns and dtypes."""
    return pd.DataFrame({name: pd.Series(dtype=dtype)
                         for name, dtype in CANDIDATE_DTYPES.items()})


def finalize_candidates(
    frame: pd.DataFrame,
    source: str,
    sort_by: list[str],
    ascending: list[bool],
    k: int,
) -> pd.DataFrame:
    """
    Sort within each user, keep the top k, and number the ranks from 1.

    `sort_by` should always end in a fully-determining tiebreaker such as
    item_id, so the output does not depend on input row order.
    """
    if k < 1:
        raise ValueError(f"k must be at least 1, got {k}.")

    if frame.empty:
        return empty_candidates()

    ranked = (
        frame.sort_values([USER_ID] + sort_by, ascending=[True] + ascending)
        .groupby(USER_ID, sort=True)
        .head(k)
        .copy()
    )

    ranked[SOURCE] = source
    ranked[SOURCE_RANK] = ranked.groupby(USER_ID).cumcount() + 1

    return (
        ranked[CANDIDATE_COLUMNS]
        .reset_index(drop=True)
        .astype(CANDIDATE_DTYPES)
    )


def validate_candidates(candidates: pd.DataFrame, expected_source: str | None = None) -> None:
    """
    Raise if a frame does not honour the candidate contract.

    Checks the columns exist, that no (user, item, source) triple repeats, and
    that source_rank is a contiguous 1..n sequence within each user and source.
    A gap in the ranks means a strategy dropped a row after ranking, which
    would quietly distort any Recall@K computed from it.
    """
    missing = [column for column in CANDIDATE_COLUMNS if column not in candidates.columns]
    if missing:
        raise ValueError(f"Candidate frame is missing columns: {missing}.")

    if candidates.empty:
        return

    if expected_source is not None:
        unexpected = set(candidates[SOURCE]) - {expected_source}
        if unexpected:
            raise ValueError(
                f"Expected only source {expected_source!r}, found {sorted(unexpected)}."
            )

    duplicated = candidates.duplicated([USER_ID, ITEM_ID, SOURCE]).sum()
    if duplicated:
        raise ValueError(
            f"Found {duplicated} repeated (user_id, item_id, source) rows; "
            "each source may propose an item at most once per user."
        )

    for (user_id, source), group in candidates.groupby([USER_ID, SOURCE]):
        expected = list(range(1, len(group) + 1))
        if sorted(group[SOURCE_RANK]) != expected:
            raise ValueError(
                f"source_rank for user {user_id} / source {source!r} is not a "
                f"contiguous 1..{len(group)} sequence."
            )

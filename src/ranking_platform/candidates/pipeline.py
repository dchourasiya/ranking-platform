"""
Which candidate sources are actually in service, and how to run them.

Not every implemented strategy belongs in the live retrieval path. A source
earns its place by contributing recall that the other sources do not already
provide, at a candidate-count cost worth paying. Sources that fail that test
are kept as measured baselines rather than deleted: knowing *how much* a
strategy does not help is a result, and it stops the same idea being
rediscovered and re-argued later.

Current membership
------------------
ACTIVE    popularity, preferred_category
BASELINE  user_history

user_history was measured, not assumed, and moved out of active retrieval on
the evidence. At a realistic retrieval budget it adds almost nothing: removing
it costs 0.011 absolute recall at K=100 (3.9% relative) and 0.003 at K=400
(0.5% relative), while its own recall plateaus at 0.024. Of the 1,888
(user, item) pairs that only user_history proposes, just 6 appear in the
validation ground truth, against 1,483 ground-truth items overall.

The honest caveat: at very small K it *is* worth its cost. At K=10 removing it
loses 41% of relative recall for a 33% candidate saving, and it wins on recall
per candidate at K=10 and K=25. But absolute recall there is ~0.04, far below
any usable operating point, so that regime does not drive the decision.

Its historical signal is not being discarded - it moves to where it is actually
strong, as ranking features (has this user seen this item, how many times) in
the feature-engineering step.
"""

from collections.abc import Callable, Iterable, Sequence

import pandas as pd

from ranking_platform.candidates.combine import combine_candidates
from ranking_platform.candidates.popularity import generate_popularity_candidates
from ranking_platform.candidates.preferred_category import (
    generate_preferred_category_candidates,
)
from ranking_platform.candidates.schema import (
    DEFAULT_K,
    SOURCE_POPULARITY,
    SOURCE_PREFERRED_CATEGORY,
    SOURCE_USER_HISTORY,
    USER_ID,
)
from ranking_platform.candidates.user_history import generate_user_history_candidates

ACTIVE_SOURCES = (SOURCE_POPULARITY, SOURCE_PREFERRED_CATEGORY)
BASELINE_SOURCES = (SOURCE_USER_HISTORY,)
ALL_SOURCES = ACTIVE_SOURCES + BASELINE_SOURCES


def _popularity(train, users, items, user_ids, k):
    return generate_popularity_candidates(train, user_ids, k=k)


def _preferred_category(train, users, items, user_ids, k):
    return generate_preferred_category_candidates(
        train, users[users[USER_ID].isin(user_ids)], items, k=k
    )


def _user_history(train, users, items, user_ids, k):
    return generate_user_history_candidates(train, user_ids, k=k)


SOURCE_BUILDERS: dict[str, Callable[..., pd.DataFrame]] = {
    SOURCE_POPULARITY: _popularity,
    SOURCE_PREFERRED_CATEGORY: _preferred_category,
    SOURCE_USER_HISTORY: _user_history,
}


def build_candidates(
    train: pd.DataFrame,
    users: pd.DataFrame,
    items: pd.DataFrame,
    user_ids: Iterable[int],
    k: int = DEFAULT_K,
    sources: Sequence[str] = ACTIVE_SOURCES,
) -> dict[str, pd.DataFrame]:
    """
    Run the requested candidate sources, keyed by source name.

    Defaults to the active pipeline. Pass `sources=ALL_SOURCES` to include the
    baseline sources as well, which is what the ablation report does.
    """
    unknown = [source for source in sources if source not in SOURCE_BUILDERS]
    if unknown:
        raise ValueError(
            f"Unknown candidate source(s): {unknown}. "
            f"Known sources: {sorted(SOURCE_BUILDERS)}."
        )

    user_ids = sorted({int(user_id) for user_id in user_ids})

    return {
        source: SOURCE_BUILDERS[source](train, users, items, user_ids, k)
        for source in sources
    }


def retrieve(
    train: pd.DataFrame,
    users: pd.DataFrame,
    items: pd.DataFrame,
    user_ids: Iterable[int],
    k: int = DEFAULT_K,
    sources: Sequence[str] = ACTIVE_SOURCES,
) -> pd.DataFrame:
    """
    The retrieval stage end to end: run the active sources and combine them
    into one deduplicated candidate set with provenance preserved.
    """
    return combine_candidates(
        list(build_candidates(train, users, items, user_ids, k, sources).values())
    )

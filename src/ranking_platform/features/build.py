
"""
Build the ranking dataset: one row per retrieved candidate, with features
computed strictly before the cutoff and relevance observed strictly after it.

Fifteen features in three groups:

    user        user_prior_interactions, user_engagement_rate,
                user_distinct_categories, user_days_since_last
    item        item_prior_interactions, item_engagement_rate,
                item_quality_score, item_price, item_days_since_last
    user-item   has_seen_item, user_item_prior_interactions, category_match,
                user_category_affinity, retrieved_n_sources,
                retrieved_best_rank

Every historical feature reads only `window.history(...)`, which ends strictly
before the cutoff. Nothing here ever touches the label window. This matters
most for has_seen_item and user_item_prior_interactions: computed over all time
they would report that the user has already seen the very item whose
interaction we are trying to predict, which is the answer rather than a
feature.

Relevance grades
----------------
    0  no interaction during the label window
    1  view
    2  click
    3  purchase

The offset exists because interactions.label already uses 0 for "view", and a
candidate that was never interacted with also needs a grade. Without the shift
"user viewed this" and "user ignored this" would collide. When a user
interacts with the same item several times in the window, the strongest signal
wins.

Which users get rows
--------------------
Only users with at least one interaction in the label window. A user with no
positives contributes candidates that are all negatives, which teaches a ranker
nothing about ordering and leaves ranking metrics undefined for that group.
"""

import pandas as pd

from ranking_platform.candidates.combine import BEST_RANK, N_SOURCES
from ranking_platform.candidates.pipeline import ACTIVE_SOURCES, retrieve
from ranking_platform.candidates.schema import DEFAULT_K, ITEM_ID, USER_ID
from ranking_platform.features.windows import RankingWindow

CATEGORY = "category"
PREFERRED_CATEGORY = "preferred_category"
TIMESTAMP = "timestamp"
LABEL = "label"
RELEVANCE = "relevance"

USER_FEATURES = [
    "user_prior_interactions",
    "user_engagement_rate",
    "user_distinct_categories",
    "user_days_since_last",
]

ITEM_FEATURES = [
    "item_prior_interactions",
    "item_engagement_rate",
    "item_quality_score",
    "item_price",
    "item_days_since_last",
]

USER_ITEM_FEATURES = [
    "has_seen_item",
    "user_item_prior_interactions",
    "category_match",
    "user_category_affinity",
    "retrieved_n_sources",
    "retrieved_best_rank",
]

FEATURE_COLUMNS = USER_FEATURES + ITEM_FEATURES + USER_ITEM_FEATURES

DATASET_COLUMNS = [USER_ID, ITEM_ID] + FEATURE_COLUMNS + [RELEVANCE]


def _seconds_to_days(delta: pd.Series) -> pd.Series:
    return delta.dt.total_seconds() / 86400.0


def _user_features(
    history: pd.DataFrame, window: RankingWindow
) -> pd.DataFrame:
    """Per-user aggregates over the history window."""
    grouped = history.groupby(USER_ID)

    features = pd.DataFrame(
        {
            "user_prior_interactions": grouped.size(),
            "user_engagement_rate": grouped[LABEL].apply(lambda s: (s > 0).mean()),
            "user_distinct_categories": grouped[CATEGORY].nunique(),
            "user_days_since_last": _seconds_to_days(
                window.cutoff - grouped[TIMESTAMP].max()
            ),
        }
    )

    return features.reset_index()


def _item_features(
    history: pd.DataFrame, items: pd.DataFrame, window: RankingWindow
) -> pd.DataFrame:
    """Per-item aggregates over the history window, joined to static attributes."""
    grouped = history.groupby(ITEM_ID)

    historical = pd.DataFrame(
        {
            "item_prior_interactions": grouped.size(),
            "item_engagement_rate": grouped[LABEL].apply(lambda s: (s > 0).mean()),
            "item_days_since_last": _seconds_to_days(
                window.cutoff - grouped[TIMESTAMP].max()
            ),
        }
    ).reset_index()

    static = items[[ITEM_ID, CATEGORY, "quality_score", "price"]].rename(
        columns={"quality_score": "item_quality_score", "price": "item_price"}
    )

    return static.merge(historical, on=ITEM_ID, how="left")


def _user_item_features(history: pd.DataFrame) -> pd.DataFrame:
    """Per (user, item) pair aggregates - the carried-forward history signal."""
    pairs = (
        history.groupby([USER_ID, ITEM_ID])
        .size()
        .rename("user_item_prior_interactions")
        .reset_index()
    )
    pairs["has_seen_item"] = True

    return pairs


def _user_category_counts(history: pd.DataFrame) -> pd.DataFrame:
    """How many of a user's history interactions fell in each category."""
    return (
        history.groupby([USER_ID, CATEGORY])
        .size()
        .rename("user_category_prior_count")
        .reset_index()
    )


def build_relevance(labels: pd.DataFrame) -> pd.DataFrame:
    """
    Grade each observed (user, item) pair in the label window.

    0 no interaction / 1 view / 2 click / 3 purchase, taking the strongest
    signal when a pair appears more than once.
    """
    graded = (
        labels.groupby([USER_ID, ITEM_ID])[LABEL]
        .max()
        .add(1)
        .rename(RELEVANCE)
        .reset_index()
    )

    return graded


def build_ranking_dataset(
    window: RankingWindow,
    interactions: pd.DataFrame,
    users: pd.DataFrame,
    items: pd.DataFrame,
    k: int = DEFAULT_K,
    sources: tuple[str, ...] = ACTIVE_SOURCES,
) -> pd.DataFrame:
    """
    One row per retrieved candidate, for every user active in the label window.

    Candidate generation and every feature use `window.history(...)` only, so
    nothing in the returned frame depends on data at or after the cutoff except
    the relevance column itself.
    """
    history = window.history(interactions)
    labels = window.labels(interactions)

    if labels.empty:
        return pd.DataFrame(columns=DATASET_COLUMNS)

    evaluation_users = sorted(labels[USER_ID].unique())

    history = history.merge(items[[ITEM_ID, CATEGORY]], on=ITEM_ID, how="left")

    candidates = retrieve(
        history, users, items, evaluation_users, k=k, sources=sources
    )
    if candidates.empty:
        return pd.DataFrame(columns=DATASET_COLUMNS)

    dataset = candidates[[USER_ID, ITEM_ID, N_SOURCES, BEST_RANK]].rename(
        columns={
            N_SOURCES: "retrieved_n_sources",
            BEST_RANK: "retrieved_best_rank",
        }
    )

    dataset = dataset.merge(
        _item_features(history, items, window), on=ITEM_ID, how="left"
    )

    if not history.empty:
        dataset = dataset.merge(_user_features(history, window), on=USER_ID, how="left")
        dataset = dataset.merge(
            _user_item_features(history), on=[USER_ID, ITEM_ID], how="left"
        )
        dataset = dataset.merge(
            _user_category_counts(history), on=[USER_ID, CATEGORY], how="left"
        )
    else:
        for column in USER_FEATURES + [
            "user_item_prior_interactions",
            "has_seen_item",
            "user_category_prior_count",
        ]:
            dataset[column] = None

    dataset = dataset.merge(
        users[[USER_ID, PREFERRED_CATEGORY]], on=USER_ID, how="left"
    )
    dataset["category_match"] = dataset[CATEGORY] == dataset[PREFERRED_CATEGORY]

    # A user or item absent from the history window has no history, which is
    # zero rather than unknown. days_since_last saturates at the lookback
    # length: "not seen in at least this long".
    lookback_days = window.lookback.total_seconds() / 86400.0

    dataset["user_prior_interactions"] = dataset["user_prior_interactions"].fillna(0)
    dataset["user_engagement_rate"] = dataset["user_engagement_rate"].fillna(0.0)
    dataset["user_distinct_categories"] = dataset["user_distinct_categories"].fillna(0)
    dataset["user_days_since_last"] = dataset["user_days_since_last"].fillna(lookback_days)
    dataset["item_prior_interactions"] = dataset["item_prior_interactions"].fillna(0)
    dataset["item_engagement_rate"] = dataset["item_engagement_rate"].fillna(0.0)
    dataset["item_days_since_last"] = dataset["item_days_since_last"].fillna(lookback_days)
    dataset["user_item_prior_interactions"] = dataset[
        "user_item_prior_interactions"
    ].fillna(0)
    dataset["has_seen_item"] = dataset["has_seen_item"].fillna(False).astype(bool)
    dataset["user_category_prior_count"] = dataset["user_category_prior_count"].fillna(0)

    dataset["user_category_affinity"] = (
        dataset["user_category_prior_count"] / dataset["user_prior_interactions"]
    ).fillna(0.0)

    dataset = dataset.merge(build_relevance(labels), on=[USER_ID, ITEM_ID], how="left")
    dataset[RELEVANCE] = dataset[RELEVANCE].fillna(0).astype("int64")

    return (
        dataset[DATASET_COLUMNS]
        .sort_values([USER_ID, ITEM_ID])
        .reset_index(drop=True)
    )


def build_all_ranking_datasets(
    windows: dict[str, RankingWindow],
    interactions: pd.DataFrame,
    users: pd.DataFrame,
    items: pd.DataFrame,
    k: int = DEFAULT_K,
    sources: tuple[str, ...] = ACTIVE_SOURCES,
) -> dict[str, pd.DataFrame]:
    """Build the train, validation and test ranking datasets."""
    return {
        name: build_ranking_dataset(window, interactions, users, items, k, sources)
        for name, window in windows.items()
    }

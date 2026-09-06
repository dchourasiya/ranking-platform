"""
Three deterministic ranking baselines. No fitted models, no dependencies.

The ranking stage exists to reorder what retrieval produced, so the question
these baselines answer is not "are they good?" but "does reordering help at
all?" That makes Baseline A - keeping retrieval's own order - the benchmark
everything else is measured against. A learned ranker that cannot beat it is
not earning its place in the system.

A  retrieval_order   score = -retrieved_best_rank. The null hypothesis.
B  hand_weighted     a weighted sum of normalised, justifiable features.
C  rank_average      Borda count: average the per-feature ranks. Scale-free.

On the hand-designed weights
----------------------------
The weights below were frozen before any validation number was looked at, and
are derived from the documented structure of the synthetic generator, whose
engagement score is

    0.45 * category_match + 0.35 * quality + 0.20 * popularity

Nothing else is encoded. In particular:

- item_price carries no weight. The generator does not use price to drive
  engagement or item sampling, so a price coefficient would assert something
  the data cannot support.
- has_seen_item carries no weight. Repeat consumption is 2.2% of events here,
  and hand-assigning it a coefficient would pre-empt what the learned ranker
  in step 8 should discover for itself. It stays in the feature set, unused by
  this baseline.

Honest caveat: deriving weights from the generator gives this baseline an
advantage it could not have in production, where the generating process is
unknown. It makes B a harder bar for step 8, which is useful, but "hand-
designed beat the learned model" would be an artifact of that advantage rather
than a transferable result.
"""

from dataclasses import dataclass

import pandas as pd

from ranking_platform.candidates.schema import ITEM_ID, USER_ID

SCORE = "score"

RETRIEVAL_ORDER = "retrieval_order"
HAND_WEIGHTED = "hand_weighted"
RANK_AVERAGE = "rank_average"

BASELINE_NAMES = (RETRIEVAL_ORDER, HAND_WEIGHTED, RANK_AVERAGE)

# Frozen before any validation run. Do not tune against validation results.
HAND_WEIGHTS: dict[str, float] = {
    "category_match": 0.30,
    "user_category_affinity": 0.15,
    "item_quality_score": 0.30,
    "item_engagement_rate": 0.10,
    "item_prior_interactions": 0.10,
    "retrieved_n_sources": 0.05,
}

# Features whose raw ranges differ enough that a weighted sum needs them on a
# common scale first.
SCALED_FEATURES = (
    "user_category_affinity",
    "item_quality_score",
    "item_engagement_rate",
    "item_prior_interactions",
    "retrieved_n_sources",
)

BORDA_FEATURES = (
    "item_engagement_rate",
    "item_quality_score",
    "user_category_affinity",
    "category_match",
    "item_prior_interactions",
)


@dataclass(frozen=True)
class MinMaxScaler:
    """
    Min-max scaling with parameters fitted once and reused.

    Fitting on the dataset being scored would let that dataset's own
    distribution influence its scores - a quiet leak of exactly the kind the
    point-in-time work was built to prevent. Fit on train, apply everywhere.
    Values outside the fitted range are clipped rather than extrapolated.
    """

    minimums: dict[str, float]
    maximums: dict[str, float]

    @classmethod
    def fit(cls, dataset: pd.DataFrame, columns=SCALED_FEATURES) -> "MinMaxScaler":
        missing = [column for column in columns if column not in dataset.columns]
        if missing:
            raise KeyError(f"Cannot fit scaler, missing columns: {missing}.")

        return cls(
            minimums={c: float(dataset[c].astype(float).min()) for c in columns},
            maximums={c: float(dataset[c].astype(float).max()) for c in columns},
        )

    def transform(self, dataset: pd.DataFrame) -> pd.DataFrame:
        scaled = dataset.copy()

        for column, minimum in self.minimums.items():
            maximum = self.maximums[column]
            spread = maximum - minimum

            values = scaled[column].astype(float)

            # A constant feature carries no ranking information; map it to 0.
            scaled[column] = (
                0.0 if spread == 0 else ((values - minimum) / spread).clip(0.0, 1.0)
            )

        return scaled


def score_retrieval_order(dataset: pd.DataFrame) -> pd.Series:
    """Baseline A: keep retrieval's ordering. Rank 1 scores highest."""
    return -dataset["retrieved_best_rank"].astype(float)


def score_hand_weighted(dataset: pd.DataFrame, scaler: MinMaxScaler) -> pd.Series:
    """Baseline B: weighted sum of normalised features, weights frozen above."""
    scaled = scaler.transform(dataset)

    total = pd.Series(0.0, index=dataset.index)
    for feature, weight in HAND_WEIGHTS.items():
        total = total + weight * scaled[feature].astype(float)

    return total


def score_rank_average(
    dataset: pd.DataFrame, features=BORDA_FEATURES
) -> pd.Series:
    """
    Baseline C: Borda count.

    Rank the candidates by each feature within each user, then average those
    ranks. Ordinal by construction, so no normalisation is possible or needed
    and no outlier can dominate. Returned negated so that higher is better,
    matching the other baselines.
    """
    grouped = dataset.groupby(USER_ID)

    average_rank = pd.Series(0.0, index=dataset.index)
    for feature in features:
        average_rank = average_rank + grouped[feature].rank(
            ascending=False, method="average"
        )

    return -(average_rank / len(features))


def rank_dataset(
    dataset: pd.DataFrame,
    baseline: str,
    scaler: MinMaxScaler | None = None,
) -> pd.DataFrame:
    """
    Score and order a ranking dataset by one baseline.

    Ordering is user, then score descending, then retrieved_n_sources
    descending, then item_id ascending. The final item_id tiebreaker is not
    cosmetic: without it the result depends on incoming row order and metrics
    drift between runs for no reason. Baseline A needs it most - with two
    sources emitting ranks 1..K, most best_rank values are shared.
    """
    if baseline == RETRIEVAL_ORDER:
        scores = score_retrieval_order(dataset)
    elif baseline == HAND_WEIGHTED:
        if scaler is None:
            raise ValueError(
                "hand_weighted requires a scaler fitted on the training dataset."
            )
        scores = score_hand_weighted(dataset, scaler)
    elif baseline == RANK_AVERAGE:
        scores = score_rank_average(dataset)
    else:
        raise ValueError(
            f"Unknown baseline {baseline!r}. Expected one of {BASELINE_NAMES}."
        )

    ranked = dataset.assign(**{SCORE: scores})

    return (
        ranked.sort_values(
            [USER_ID, SCORE, "retrieved_n_sources", ITEM_ID],
            ascending=[True, False, False, True],
        )
        .reset_index(drop=True)
    )

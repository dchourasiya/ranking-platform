"""
The history / cutoff / label windows that define each ranking dataset.

A ranking dataset is a snapshot taken at one instant. At the cutoff T we look
backwards to build features, and forwards to see what actually happened:

    [-------- history --------)  T  [-------- labels --------)
      features computed here          relevance observed here

T is a property of the *window*, not of an individual row. Every candidate in a
dataset shares it. That is forced by the problem: a negative candidate is an
item the user never interacted with, so it has no timestamp of its own to
anchor a cutoff to. It also matches how the system would really run - at time T
you produce recommendations, then observe the following period.

Three windows, each posing the same 26-day prediction problem:

    TRAIN       history < 2025-04-10   labels 2025-04-10 -> 2025-05-07
    VALIDATION  history < 2025-05-07   labels 2025-05-07 -> 2025-06-02
    TEST        history < 2025-06-02   labels 2025-06-02 -> end

The training label window is carved out of the *end* of the original training
split, so no validation or test event is ever used as a training label. Each
window's history stops strictly at its own cutoff, so no feature can see past
its prediction time.

Test history legitimately includes the validation period: at final evaluation
time all prior data really is available. Test *labels* stay untouched.

On the fixed lookback
---------------------
History is a fixed 98-day window rather than everything-before-T. 98 days is
the most history available at the earliest cutoff, so using it everywhere makes
the three datasets comparable. With expanding history the same feature drifts
badly - mean user_prior_interactions runs 11.1 / 14.1 / 17.1 across the three
cutoffs, a 54% inflation, so "16 prior interactions" would mean a heavy user at
training time and an average one at test time. That is train/serve skew, and it
degrades a model quietly. With the fixed window the spread falls to 1.3%.

This value is locked deliberately and must not be tuned against test
performance.
"""

from dataclasses import dataclass

import pandas as pd

from ranking_platform.splits.time_split import (
    SplitBoundaries,
    boundaries_from_interactions,
)

TRAIN = "train"
VALIDATION = "validation"
TEST = "test"

WINDOW_NAMES = (TRAIN, VALIDATION, TEST)

DEFAULT_LOOKBACK_DAYS = 98

TIMESTAMP = "timestamp"


@dataclass(frozen=True)
class RankingWindow:
    """
    One snapshot: look back over `lookback` for features, forward to
    `label_end` for relevance.

    `label_end` of None means "to the end of the data", which is how the test
    window reaches the final interaction without a special-cased comparison.
    """

    name: str
    cutoff: pd.Timestamp
    label_end: pd.Timestamp | None
    lookback: pd.Timedelta

    @property
    def history_start(self) -> pd.Timestamp:
        return self.cutoff - self.lookback

    def history(self, interactions: pd.DataFrame) -> pd.DataFrame:
        """Rows usable for features: [cutoff - lookback, cutoff)."""
        timestamps = interactions[TIMESTAMP]
        return interactions[
            (timestamps >= self.history_start) & (timestamps < self.cutoff)
        ]

    def labels(self, interactions: pd.DataFrame) -> pd.DataFrame:
        """Rows that supply relevance: [cutoff, label_end)."""
        timestamps = interactions[TIMESTAMP]
        after_cutoff = timestamps >= self.cutoff

        if self.label_end is None:
            return interactions[after_cutoff]

        return interactions[after_cutoff & (timestamps < self.label_end)]


def build_ranking_windows(
    interactions: pd.DataFrame,
    boundaries: SplitBoundaries | None = None,
    lookback_days: int = DEFAULT_LOOKBACK_DAYS,
) -> dict[str, RankingWindow]:
    """
    Derive the three ranking windows from the chronological split.

    The training label window is sized to match the validation window exactly,
    so all three datasets predict over the same horizon and their metrics are
    comparable.
    """
    if lookback_days < 1:
        raise ValueError(f"lookback_days must be at least 1, got {lookback_days}.")

    if boundaries is None:
        boundaries = boundaries_from_interactions(interactions)

    lookback = pd.Timedelta(days=lookback_days)
    horizon = boundaries.validation_end - boundaries.train_end

    train_cutoff = boundaries.train_end - horizon

    if train_cutoff <= boundaries.first_timestamp:
        raise ValueError(
            "Training period is too short to carve a label window matching the "
            "validation horizon."
        )

    return {
        TRAIN: RankingWindow(
            name=TRAIN,
            cutoff=train_cutoff,
            label_end=boundaries.train_end,
            lookback=lookback,
        ),
        VALIDATION: RankingWindow(
            name=VALIDATION,
            cutoff=boundaries.train_end,
            label_end=boundaries.validation_end,
            lookback=lookback,
        ),
        TEST: RankingWindow(
            name=TEST,
            cutoff=boundaries.validation_end,
            label_end=None,
            lookback=lookback,
        ),
    }

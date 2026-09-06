"""
Global chronological train / validation / test split.

The dataset's elapsed time window is divided at two fixed timestamps: the
oldest period trains, the middle period validates, the newest period tests.
Splitting is global - every row is assigned by its own timestamp alone, never
per user and never at random.

Why it has to work this way:

- A random split scatters each user's timeline across all three sets, so the
  model interpolates inside a period it has already seen instead of predicting
  forward. Offline metrics look excellent and production performance collapses.
- A per-user split leaks across users. User A's June behaviour would sit in
  training while user B's May behaviour is being predicted, and collaborative
  signal means A's later activity carries information about B's earlier
  activity.
- Boundaries are timestamps rather than row-count quantiles, so the semantics
  stay "past predicts future" even when traffic volume is uneven. On real data
  a 70% share of *time* is rarely a 70% share of *rows*, and time is the part
  that remains meaningful.

The test period is reserved for final evaluation. Use validation for model and
feature selection; every extra look at the test set leaks through the person
making the decisions, however correct the code is.

Note that this split constrains which *rows* are visible. It does not by itself
make features point-in-time correct: an aggregate computed over the whole
training window can still incorporate rows that postdate the row being
predicted. That is a separate defence, handled during feature engineering.
"""

from dataclasses import dataclass

import pandas as pd

TRAIN = "train"
VALIDATION = "validation"
TEST = "test"

SPLIT_NAMES = (TRAIN, VALIDATION, TEST)

DEFAULT_TRAIN_FRACTION = 0.70
DEFAULT_VALIDATION_FRACTION = 0.15


@dataclass(frozen=True)
class SplitBoundaries:
    """
    The two cutoffs that define a chronological three-way split.

    Intervals are half-open, so every row falls in exactly one split:

        train       first_timestamp <= t <  train_end
        validation  train_end       <= t <  validation_end
        test        validation_end  <= t <= last_timestamp
    """

    first_timestamp: pd.Timestamp
    train_end: pd.Timestamp
    validation_end: pd.Timestamp
    last_timestamp: pd.Timestamp

    @property
    def span(self) -> pd.Timedelta:
        return self.last_timestamp - self.first_timestamp

    def duration(self, split: str) -> pd.Timedelta:
        if split == TRAIN:
            return self.train_end - self.first_timestamp
        if split == VALIDATION:
            return self.validation_end - self.train_end
        if split == TEST:
            return self.last_timestamp - self.validation_end
        raise ValueError(f"Unknown split: {split!r}. Expected one of {SPLIT_NAMES}.")


def compute_boundaries(
    first_timestamp: pd.Timestamp,
    last_timestamp: pd.Timestamp,
    train_fraction: float = DEFAULT_TRAIN_FRACTION,
    validation_fraction: float = DEFAULT_VALIDATION_FRACTION,
) -> SplitBoundaries:
    """
    Derive the two cutoff timestamps from a dataset's time window.

    Fractions are of *elapsed time*, not of row count.
    """
    if train_fraction <= 0 or validation_fraction <= 0:
        raise ValueError("Fractions must be positive.")

    if train_fraction + validation_fraction >= 1:
        raise ValueError(
            "train_fraction + validation_fraction must leave room for a test "
            f"period, got {train_fraction} + {validation_fraction}."
        )

    first_timestamp = pd.Timestamp(first_timestamp)
    last_timestamp = pd.Timestamp(last_timestamp)

    if last_timestamp <= first_timestamp:
        raise ValueError(
            "last_timestamp must be after first_timestamp; a dataset with no "
            "elapsed time cannot be split chronologically."
        )

    span = last_timestamp - first_timestamp

    return SplitBoundaries(
        first_timestamp=first_timestamp,
        train_end=first_timestamp + span * train_fraction,
        validation_end=first_timestamp
        + span * (train_fraction + validation_fraction),
        last_timestamp=last_timestamp,
    )


def boundaries_from_interactions(
    interactions: pd.DataFrame,
    train_fraction: float = DEFAULT_TRAIN_FRACTION,
    validation_fraction: float = DEFAULT_VALIDATION_FRACTION,
    timestamp_column: str = "timestamp",
) -> SplitBoundaries:
    """Derive boundaries from the interactions table's own time window."""
    if timestamp_column not in interactions.columns:
        raise KeyError(f"No {timestamp_column!r} column in interactions.")

    if interactions.empty:
        raise ValueError("Cannot derive boundaries from an empty table.")

    timestamps = pd.to_datetime(interactions[timestamp_column])

    return compute_boundaries(
        first_timestamp=timestamps.min(),
        last_timestamp=timestamps.max(),
        train_fraction=train_fraction,
        validation_fraction=validation_fraction,
    )


def assign_splits(
    interactions: pd.DataFrame,
    boundaries: SplitBoundaries,
    timestamp_column: str = "timestamp",
) -> pd.Series:
    """
    Label each row with its split, based only on that row's own timestamp.

    Returned Series is aligned to the input index.
    """
    timestamps = pd.to_datetime(interactions[timestamp_column])

    labels = pd.Series(TEST, index=interactions.index, name="split")
    labels[timestamps < boundaries.validation_end] = VALIDATION
    labels[timestamps < boundaries.train_end] = TRAIN

    return labels


def split_interactions(
    interactions: pd.DataFrame,
    boundaries: SplitBoundaries | None = None,
    train_fraction: float = DEFAULT_TRAIN_FRACTION,
    validation_fraction: float = DEFAULT_VALIDATION_FRACTION,
    timestamp_column: str = "timestamp",
) -> dict[str, pd.DataFrame]:
    """
    Split interactions chronologically into train, validation and test.

    Pass explicit `boundaries` to pin the cutoffs; otherwise they are derived
    from this table's own time window. Every input row appears in exactly one
    output frame.
    """
    if boundaries is None:
        boundaries = boundaries_from_interactions(
            interactions,
            train_fraction=train_fraction,
            validation_fraction=validation_fraction,
            timestamp_column=timestamp_column,
        )

    labels = assign_splits(interactions, boundaries, timestamp_column)

    return {
        name: interactions[labels == name].copy() for name in SPLIT_NAMES
    }


def summarize_splits(
    splits: dict[str, pd.DataFrame],
    boundaries: SplitBoundaries,
    timestamp_column: str = "timestamp",
) -> pd.DataFrame:
    """
    Build a per-split summary: row counts, time coverage, and how much of each
    split is made up of users and items already seen during training.

    The cold-start columns are the ones worth watching. A validation or test
    user with no training history cannot be served by any model that relies on
    user history, so a split where that share is high says something important
    about how the offline metric will translate.
    """
    train_users = set(splits[TRAIN]["user_id"])
    train_items = set(splits[TRAIN]["item_id"])

    total_rows = sum(len(frame) for frame in splits.values())

    records = []
    for name in SPLIT_NAMES:
        frame = splits[name]
        timestamps = pd.to_datetime(frame[timestamp_column])

        users = set(frame["user_id"])
        items = set(frame["item_id"])

        records.append(
            {
                "split": name,
                "rows": len(frame),
                "row_share": len(frame) / total_rows if total_rows else 0.0,
                "time_share": (
                    boundaries.duration(name) / boundaries.span
                    if boundaries.span
                    else 0.0
                ),
                "first_timestamp": timestamps.min() if len(frame) else pd.NaT,
                "last_timestamp": timestamps.max() if len(frame) else pd.NaT,
                "users": len(users),
                "items": len(items),
                "users_with_train_history": len(users & train_users),
                "users_without_train_history": len(users - train_users),
                "items_with_train_history": len(items & train_items),
                "items_without_train_history": len(items - train_items),
            }
        )

    return pd.DataFrame.from_records(records)


def load_interactions(db_path: str = "data/ranking.duckdb") -> pd.DataFrame:
    """Read the interactions table from DuckDB, read-only."""
    import duckdb

    with duckdb.connect(db_path, read_only=True) as con:
        return con.execute("SELECT * FROM interactions").df()


def _print_report(
    boundaries: SplitBoundaries, summary: pd.DataFrame
) -> None:  # pragma: no cover - presentation only
    print("Cutoffs derived from the dataset time window:")
    print(f"  first interaction : {boundaries.first_timestamp}")
    print(f"  train      ends   : {boundaries.train_end}")
    print(f"  validation ends   : {boundaries.validation_end}")
    print(f"  last  interaction : {boundaries.last_timestamp}")
    print()

    for row in summary.itertuples():
        print(
            f"  {row.split:<11} {row.rows:>6} rows "
            f"({row.row_share:5.1%} of rows, {row.time_share:5.1%} of time)  "
            f"{row.users:>4} users, {row.items:>4} items"
        )

    print()
    for row in summary.itertuples():
        if row.split == TRAIN:
            continue
        print(
            f"  {row.split:<11} cold-start users: "
            f"{row.users_without_train_history}/{row.users}  "
            f"items: {row.items_without_train_history}/{row.items}"
        )


if __name__ == "__main__":  # pragma: no cover - manual inspection entry point
    interactions = load_interactions()
    boundaries = boundaries_from_interactions(interactions)
    splits = split_interactions(interactions, boundaries)

    _print_report(boundaries, summarize_splits(splits, boundaries))

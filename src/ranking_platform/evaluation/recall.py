"""
Recall@K for candidate generation.

Recall@K asks the only question that matters at the retrieval stage: of the
items a user actually interacted with, what share made it into the candidate
set at all? Retrieval sets a hard ceiling on the whole system - an item that
never becomes a candidate cannot be ranked, so no amount of ranking skill
downstream can recover it.

Two averages are reported, because they answer different questions:

    macro  mean of per-user recall. Every user counts equally, so a handful of
           very active users cannot mask poor service to everyone else. This is
           the headline number.
    micro  total hits divided by total ground-truth items. Weighted towards
           heavy users, so it reflects aggregate event coverage.

Users who have ground truth but received no candidates score 0 rather than
being dropped. Excluding them would flatter any source that simply declines to
serve part of the population - user_history cannot serve a user with no
history, and that is a real failure to retrieve, not a missing measurement.

On comparing sources fairly
---------------------------
Combined recall is NOT directly comparable to a single source's recall at the
same K. Each source contributes up to K candidates, so the union can be up to
three times larger. Higher recall from a larger net is not a better strategy,
it is simply a bigger budget. Every figure is therefore reported next to the
mean candidate-set size that produced it, which makes the real axis recall per
unit of retrieval cost.
"""

from collections.abc import Mapping, Sequence

import pandas as pd

from ranking_platform.candidates.combine import combine_candidates
from ranking_platform.candidates.schema import ITEM_ID, SOURCE_RANK, USER_ID

COMBINED = "combined"


def build_ground_truth(
    evaluation_interactions: pd.DataFrame,
) -> dict[int, frozenset[int]]:
    """
    Map each user to the set of items they interacted with in the evaluation
    window.

    Deduplicated: a user who viewed the same item three times contributes one
    item to recall, not three. Recall is about item coverage.
    """
    for column in (USER_ID, ITEM_ID):
        if column not in evaluation_interactions.columns:
            raise KeyError(f"No {column!r} column in evaluation interactions.")

    grouped = evaluation_interactions.groupby(USER_ID)[ITEM_ID].apply(frozenset)

    return {int(user_id): items for user_id, items in grouped.items()}


def truncate_to_k(candidates: pd.DataFrame, k: int) -> pd.DataFrame:
    """Keep only each source's top k candidates per user."""
    if k < 1:
        raise ValueError(f"k must be at least 1, got {k}.")

    if candidates.empty:
        return candidates

    if SOURCE_RANK not in candidates.columns:
        raise KeyError(f"No {SOURCE_RANK!r} column to truncate on.")

    return candidates[candidates[SOURCE_RANK] <= k]


def recall_per_user(
    candidates: pd.DataFrame,
    ground_truth: Mapping[int, frozenset[int]],
) -> pd.DataFrame:
    """
    Per-user recall over an already-truncated candidate set.

    Every user present in `ground_truth` gets a row, including users the
    candidate set never reached.
    """
    if not ground_truth:
        raise ValueError("Ground truth is empty; nothing to evaluate.")

    retrieved: dict[int, set[int]] = {}
    if not candidates.empty:
        grouped = candidates.groupby(USER_ID)[ITEM_ID].apply(set)
        retrieved = {int(user_id): items for user_id, items in grouped.items()}

    records = []
    for user_id, truth in ground_truth.items():
        user_candidates = retrieved.get(user_id, set())
        hits = len(user_candidates & truth)

        records.append(
            {
                USER_ID: user_id,
                "n_truth": len(truth),
                "n_candidates": len(user_candidates),
                "n_hits": hits,
                "recall": hits / len(truth) if truth else 0.0,
            }
        )

    return pd.DataFrame.from_records(records).sort_values(USER_ID).reset_index(drop=True)


def summarize_recall(per_user: pd.DataFrame) -> dict[str, float]:
    """Collapse per-user recall into the reported summary statistics."""
    total_truth = per_user["n_truth"].sum()

    return {
        "recall_macro": float(per_user["recall"].mean()),
        "recall_micro": (
            float(per_user["n_hits"].sum() / total_truth) if total_truth else 0.0
        ),
        "mean_candidates": float(per_user["n_candidates"].mean()),
        "users_evaluated": int(len(per_user)),
        "users_with_candidates": int((per_user["n_candidates"] > 0).sum()),
    }


def evaluate_sources(
    candidates_by_source: Mapping[str, pd.DataFrame],
    ground_truth: Mapping[int, frozenset[int]],
    k_values: Sequence[int],
    include_combined: bool = True,
) -> pd.DataFrame:
    """
    Evaluate every source, and their union, across a range of k.

    The combined row at a given k is the union of each source's top k, so its
    mean_candidates is larger than any single source's. Read recall against
    that column, never on its own.
    """
    if not k_values:
        raise ValueError("Provide at least one value of k.")

    records = []
    for k in k_values:
        truncated = {
            source: truncate_to_k(frame, k)
            for source, frame in candidates_by_source.items()
        }

        for source, frame in truncated.items():
            summary = summarize_recall(recall_per_user(frame, ground_truth))
            records.append({"source": source, "k": k, **summary})

        if include_combined:
            combined = combine_candidates(list(truncated.values()))
            summary = summarize_recall(recall_per_user(combined, ground_truth))
            records.append({"source": COMBINED, "k": k, **summary})

    return pd.DataFrame.from_records(records)


def compare_source_sets(
    candidates_by_source: Mapping[str, pd.DataFrame],
    ground_truth: Mapping[int, frozenset[int]],
    k_values: Sequence[int],
    source_sets: Mapping[str, Sequence[str]],
) -> pd.DataFrame:
    """
    Ablation: evaluate the combined candidate set for several named subsets of
    sources, so the contribution of any one source can be isolated.

    Returns one row per (variant, k) with recall and the candidate budget that
    produced it. Comparing two variants is only meaningful when both numbers
    are read together - a variant that retrieves more will usually recall more,
    and that is a bigger budget rather than a better strategy.
    """
    if not source_sets:
        raise ValueError("Provide at least one named source set.")

    records = []
    for variant, sources in source_sets.items():
        missing = [s for s in sources if s not in candidates_by_source]
        if missing:
            raise KeyError(f"Variant {variant!r} needs missing sources: {missing}.")

        for k in k_values:
            truncated = [
                truncate_to_k(candidates_by_source[source], k) for source in sources
            ]
            combined = combine_candidates(truncated)
            summary = summarize_recall(recall_per_user(combined, ground_truth))
            records.append({"variant": variant, "k": k, **summary})

    return pd.DataFrame.from_records(records)

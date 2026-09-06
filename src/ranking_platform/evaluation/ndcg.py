"""
Normalised Discounted Cumulative Gain, in two framings.

NDCG asks: given the ordering we produced, how much graded relevance sits near
the top, compared with the best ordering that was possible?

    DCG@k  = sum over positions i=1..k of  (2^rel_i - 1) / log2(i + 1)
    NDCG@k = DCG@k / IDCG@k

The 2^rel - 1 gain means a purchase (grade 3) is worth far more than a view
(grade 1), and the log discount means a relevant item at position 1 counts for
much more than the same item at position 20.

Two ideal orderings, two questions
----------------------------------
candidate-set NDCG
    The ideal is the best arrangement of the candidates we were actually given.
    This measures pure reordering skill with retrieval held fixed, which is
    what the ranking stage is responsible for. Users whose candidate set
    contains nothing relevant are excluded: the ranker cannot possibly score
    on them, and counting them as zero would charge ranking for a retrieval
    failure.

retrieval-aware NDCG
    The ideal is the best arrangement of everything the user actually
    interacted with, including items retrieval never proposed. This measures
    the end-to-end system and is capped by Recall@K. Every user counts, and a
    user whose relevant items were never retrieved scores zero - because from
    their point of view the system did fail.

Report both. The first tells you whether the ranker is doing its job; the
second tells you what the user experiences.
"""

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from ranking_platform.candidates.schema import ITEM_ID, USER_ID

RELEVANCE = "relevance"
SCORE = "score"

CANDIDATE_SET = "candidate_set"
RETRIEVAL_AWARE = "retrieval_aware"


def dcg(relevances: Sequence[float]) -> float:
    """Discounted cumulative gain of an ordered list of relevance grades."""
    grades = np.asarray(list(relevances), dtype=float)

    if grades.size == 0:
        return 0.0

    discounts = np.log2(np.arange(2, grades.size + 2))

    return float(np.sum((np.power(2.0, grades) - 1.0) / discounts))


def ndcg_at_k(
    ranked_relevances: Sequence[float],
    k: int,
    ideal_relevances: Sequence[float] | None = None,
) -> float:
    """
    NDCG@k for one user.

    `ideal_relevances` defaults to the ranked grades themselves, which gives
    the candidate-set framing. Pass the user's full set of true grades for the
    retrieval-aware framing.

    Returns NaN when no ideal gain exists, so callers can decide whether to
    exclude the user or score them zero.
    """
    if k < 1:
        raise ValueError(f"k must be at least 1, got {k}.")

    ranked = list(ranked_relevances)[:k]

    ideal_source = (
        list(ranked_relevances) if ideal_relevances is None else list(ideal_relevances)
    )
    ideal = sorted(ideal_source, reverse=True)[:k]

    ideal_gain = dcg(ideal)

    if ideal_gain == 0.0:
        return float("nan")

    return dcg(ranked) / ideal_gain


def ndcg_per_user(
    scored: pd.DataFrame,
    k: int,
    full_relevance: Mapping[int, Sequence[int]] | None = None,
) -> pd.DataFrame:
    """
    NDCG@k for every user in a scored candidate frame.

    `scored` must already be ordered as the baseline intends - this function
    does not re-sort, so tie-breaking stays the caller's responsibility and
    stays explicit.

    Pass `full_relevance` (user_id -> all true grades in the label window) for
    the retrieval-aware framing; omit it for the candidate-set framing.
    """
    records = []

    for user_id, group in scored.groupby(USER_ID, sort=True):
        ranked = group[RELEVANCE].tolist()

        ideal = None if full_relevance is None else full_relevance.get(int(user_id), [])

        records.append(
            {
                USER_ID: int(user_id),
                "n_candidates": len(ranked),
                "n_relevant": int((group[RELEVANCE] > 0).sum()),
                f"ndcg@{k}": ndcg_at_k(ranked, k, ideal),
            }
        )

    return pd.DataFrame.from_records(records)


def summarize_ndcg(per_user: pd.DataFrame, k: int, framing: str) -> dict[str, float]:
    """
    Collapse per-user NDCG into a reported figure.

    Under the candidate-set framing, users with no relevant candidate have no
    achievable gain and are excluded. Under the retrieval-aware framing those
    users are real failures and score zero.
    """
    column = f"ndcg@{k}"
    values = per_user[column]

    if framing == CANDIDATE_SET:
        scored = values.dropna()
    elif framing == RETRIEVAL_AWARE:
        scored = values.fillna(0.0)
    else:
        raise ValueError(
            f"Unknown framing {framing!r}; expected {CANDIDATE_SET!r} or "
            f"{RETRIEVAL_AWARE!r}."
        )

    return {
        "framing": framing,
        "k": k,
        f"ndcg@{k}": float(scored.mean()) if len(scored) else 0.0,
        "users_scored": int(len(scored)),
        "users_total": int(len(per_user)),
    }


def build_full_relevance(labels: pd.DataFrame) -> dict[int, list[int]]:
    """
    Every true grade per user in the label window, including items retrieval
    never proposed. This is what makes the retrieval-aware ideal honest.
    """
    graded = (
        labels.groupby([USER_ID, ITEM_ID])["label"].max().add(1).reset_index()
    )

    return {
        int(user_id): group["label"].tolist()
        for user_id, group in graded.groupby(USER_ID, sort=True)
    }

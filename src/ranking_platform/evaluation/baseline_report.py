"""
Compare the ranking baselines on validation.

This module builds the TRAIN and VALIDATION ranking datasets and nothing else.
The test window is never constructed here, deliberately: the cheapest way to
avoid peeking at test is for it not to exist in the process. Test is read once,
at the end of step 9, after the final model is locked.

Train is used only to fit the min-max scaler for the hand-weighted baseline.
None of these baselines has learnable parameters.

Two NDCG framings are reported side by side:

    candidate-set     pure reordering skill, retrieval held fixed
    retrieval-aware   end-to-end quality, capped by Recall@K

Run it with:

    uv run python -m ranking_platform.evaluation.baseline_report
"""

import pandas as pd

from ranking_platform.evaluation.candidate_report import load_tables
from ranking_platform.evaluation.ndcg import (
    CANDIDATE_SET,
    RETRIEVAL_AWARE,
    build_full_relevance,
    ndcg_per_user,
    summarize_ndcg,
)
from ranking_platform.features.build import build_ranking_dataset
from ranking_platform.features.windows import TRAIN, VALIDATION, build_ranking_windows
from ranking_platform.ranking.baselines import (
    BASELINE_NAMES,
    HAND_WEIGHTED,
    MinMaxScaler,
    rank_dataset,
)

DEFAULT_K_VALUES = (10, 25, 50)

DEFAULT_CANDIDATE_K = 100


def build_baseline_comparison(
    db_path: str = "data/ranking.duckdb",
    k_values: tuple[int, ...] = DEFAULT_K_VALUES,
    candidate_k: int = DEFAULT_CANDIDATE_K,
) -> pd.DataFrame:
    """Score every baseline on validation and report both NDCG framings."""
    interactions, users, items = load_tables(db_path)
    windows = build_ranking_windows(interactions)

    train = build_ranking_dataset(
        windows[TRAIN], interactions, users, items, k=candidate_k
    )
    validation = build_ranking_dataset(
        windows[VALIDATION], interactions, users, items, k=candidate_k
    )

    scaler = MinMaxScaler.fit(train)

    full_relevance = build_full_relevance(windows[VALIDATION].labels(interactions))

    records = []
    for baseline in BASELINE_NAMES:
        ranked = rank_dataset(
            validation, baseline, scaler=scaler if baseline == HAND_WEIGHTED else None
        )

        for k in k_values:
            candidate_view = ndcg_per_user(ranked, k)
            records.append(
                {"baseline": baseline, **summarize_ndcg(candidate_view, k, CANDIDATE_SET)}
            )

            aware_view = ndcg_per_user(ranked, k, full_relevance=full_relevance)
            records.append(
                {"baseline": baseline, **summarize_ndcg(aware_view, k, RETRIEVAL_AWARE)}
            )

    return pd.DataFrame.from_records(records)


def _print_comparison(report: pd.DataFrame) -> None:  # pragma: no cover - presentation
    print("Validation only. The test ranking dataset is never constructed.\n")

    for framing, title in (
        (CANDIDATE_SET, "CANDIDATE-SET NDCG  (pure reordering skill)  <- headline"),
        (RETRIEVAL_AWARE, "RETRIEVAL-AWARE NDCG  (end-to-end, capped by Recall@K)"),
    ):
        print(title)
        subset = report[report["framing"] == framing]

        ks = sorted(subset["k"].unique())
        header = "".join(f"{'NDCG@' + str(k):>12}" for k in ks)
        print(f"  {'baseline':<18}{header}{'users':>10}")
        print("  " + "-" * (18 + 12 * len(ks) + 10))

        for baseline in BASELINE_NAMES:
            rows = subset[subset["baseline"] == baseline].set_index("k")
            cells = "".join(f"{rows.loc[k, f'ndcg@{k}']:>12.4f}" for k in ks)
            served = f"{int(rows.iloc[0]['users_scored'])}/{int(rows.iloc[0]['users_total'])}"
            print(f"  {baseline:<18}{cells}{served:>10}")
        print()


if __name__ == "__main__":  # pragma: no cover - manual inspection entry point
    _print_comparison(build_baseline_comparison())

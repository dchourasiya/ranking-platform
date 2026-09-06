"""
End-to-end Recall@K report for candidate generation.

Wires the pipeline together: split the interactions chronologically, build
candidates from the training window only, and score them against what actually
happened in the validation window.

Three sections are reported:

1. the ACTIVE retrieval pipeline, per source and combined
2. the BASELINE sources, kept and measured but not in service
3. the ABLATION that justifies that membership

Section 3 is the reason section 2 exists. Deleting a strategy that did not help
would leave no record of how much it did not help, and the idea would be
rediscovered and re-argued later. Keeping the measurement is cheaper.

Evaluation runs against VALIDATION, never TEST. The test period stays sealed
for final evaluation - tuning against it would leak through the person reading
the numbers, however correct the code is.

Run it with:

    uv run python -m ranking_platform.evaluation.candidate_report
"""

import pandas as pd

from ranking_platform.candidates.pipeline import (
    ACTIVE_SOURCES,
    ALL_SOURCES,
    BASELINE_SOURCES,
    build_candidates,
)
from ranking_platform.evaluation.recall import (
    COMBINED,
    build_ground_truth,
    compare_source_sets,
    evaluate_sources,
)
from ranking_platform.splits.time_split import (
    TRAIN,
    VALIDATION,
    boundaries_from_interactions,
    split_interactions,
)

DB_PATH = "data/ranking.duckdb"

DEFAULT_K_VALUES = (10, 25, 50, 100, 200, 400)

WITH_HISTORY = "with_user_history"
WITHOUT_HISTORY = "without_user_history"


def load_tables(db_path: str = DB_PATH) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Read interactions, users and items from DuckDB, read-only."""
    import duckdb

    with duckdb.connect(db_path, read_only=True) as con:
        return (
            con.execute("SELECT * FROM interactions").df(),
            con.execute("SELECT * FROM users").df(),
            con.execute("SELECT * FROM items").df(),
        )


def build_evaluation_inputs(
    db_path: str = DB_PATH, k: int = max(DEFAULT_K_VALUES)
) -> tuple[dict[str, pd.DataFrame], dict[int, frozenset[int]]]:
    """
    Produce every source's candidates plus the validation ground truth.

    All sources are built, including baseline ones, so the ablation can be
    computed without generating candidates twice.
    """
    interactions, users, items = load_tables(db_path)

    splits = split_interactions(interactions, boundaries_from_interactions(interactions))
    train, validation = splits[TRAIN], splits[VALIDATION]

    ground_truth = build_ground_truth(validation)
    evaluation_users = sorted(ground_truth)

    candidates = build_candidates(
        train, users, items, evaluation_users, k=k, sources=ALL_SOURCES
    )

    return candidates, ground_truth


def build_report(
    db_path: str = DB_PATH,
    k_values: tuple[int, ...] = DEFAULT_K_VALUES,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (per-source recall table, ablation table)."""
    candidates, ground_truth = build_evaluation_inputs(db_path, k=max(k_values))

    # Per-source rows cover every source, including baseline ones. The COMBINED
    # row must reflect the ACTIVE pipeline only - combining everything here
    # would quietly reintroduce the source the ablation just removed.
    individual = evaluate_sources(
        candidates, ground_truth, k_values, include_combined=False
    )
    active_combined = evaluate_sources(
        {source: candidates[source] for source in ACTIVE_SOURCES},
        ground_truth,
        k_values,
    )
    per_source = pd.concat(
        [individual, active_combined[active_combined["source"] == COMBINED]],
        ignore_index=True,
    )

    ablation = compare_source_sets(
        candidates,
        ground_truth,
        k_values,
        source_sets={WITH_HISTORY: ALL_SOURCES, WITHOUT_HISTORY: ACTIVE_SOURCES},
    )

    return per_source, ablation


def _print_source_table(
    per_source: pd.DataFrame, sources: tuple[str, ...], title: str
) -> None:  # pragma: no cover - presentation only
    print(title)
    print(
        f"  {'source':<19}{'K':>5}{'recall@K':>10}{'micro':>8}"
        f"{'mean cand':>11}{'served':>9}"
    )
    print("  " + "-" * 62)

    rows = per_source[per_source["source"].isin(sources)]
    for _, group in rows.groupby("k", sort=True):
        for row in group.itertuples():
            served = f"{row.users_with_candidates}/{row.users_evaluated}"
            print(
                f"  {row.source:<19}{row.k:>5}{row.recall_macro:>10.3f}"
                f"{row.recall_micro:>8.3f}{row.mean_candidates:>11.1f}{served:>9}"
            )
    print()


def _print_ablation(ablation: pd.DataFrame) -> None:  # pragma: no cover - presentation
    print("3. ABLATION - does user_history earn a place in active retrieval?\n")
    print(
        f"  {'K':>5}{'recall with':>13}{'recall w/o':>12}{'abs loss':>10}"
        f"{'rel loss':>10}{'cand with':>11}{'cand w/o':>10}{'saved':>8}"
    )
    print("  " + "-" * 79)

    wide = ablation.set_index(["variant", "k"])
    for k in sorted(ablation["k"].unique()):
        with_h = wide.loc[(WITH_HISTORY, k)]
        without_h = wide.loc[(WITHOUT_HISTORY, k)]

        abs_loss = with_h["recall_macro"] - without_h["recall_macro"]
        rel_loss = abs_loss / with_h["recall_macro"] if with_h["recall_macro"] else 0.0
        saved = with_h["mean_candidates"] - without_h["mean_candidates"]
        saved_pct = saved / with_h["mean_candidates"] if with_h["mean_candidates"] else 0.0

        print(
            f"  {k:>5}{with_h['recall_macro']:>13.4f}{without_h['recall_macro']:>12.4f}"
            f"{abs_loss:>10.4f}{rel_loss:>9.1%}"
            f"{with_h['mean_candidates']:>11.1f}{without_h['mean_candidates']:>10.1f}"
            f"{saved_pct:>8.1%}"
        )
    print()


if __name__ == "__main__":  # pragma: no cover - manual inspection entry point
    per_source, ablation = build_report()

    print("Evaluating against the VALIDATION split. Test period untouched.\n")

    _print_source_table(
        per_source,
        ACTIVE_SOURCES + (COMBINED,),
        "1. ACTIVE retrieval pipeline\n",
    )
    _print_source_table(
        per_source,
        BASELINE_SOURCES,
        "2. BASELINE sources - measured and kept, not in active service\n",
    )
    _print_ablation(ablation)

    print(f"  Active sources : {', '.join(ACTIVE_SOURCES)}")
    print(f"  Baseline only  : {', '.join(BASELINE_SOURCES)}")

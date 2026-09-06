"""
Tests for the three ranking baselines.

Two things matter most here. First, the frozen hand-designed weights must stay
frozen and must not quietly acquire coefficients we cannot justify - there are
explicit guards for item_price and has_seen_item. Second, ordering must be
fully deterministic, because a baseline whose result depends on incoming row
order produces metrics that drift between runs.
"""

import pandas as pd
import pytest

from ranking_platform.ranking.baselines import (
    BORDA_FEATURES,
    HAND_WEIGHTED,
    HAND_WEIGHTS,
    RANK_AVERAGE,
    RETRIEVAL_ORDER,
    SCALED_FEATURES,
    MinMaxScaler,
    rank_dataset,
    score_rank_average,
    score_retrieval_order,
)


@pytest.fixture
def dataset():
    """Four candidates for one user, with deliberately contrasting features."""
    return pd.DataFrame(
        {
            "user_id": [1, 1, 1, 1],
            "item_id": [10, 11, 12, 13],
            "user_prior_interactions": [8, 8, 8, 8],
            "user_engagement_rate": [0.5, 0.5, 0.5, 0.5],
            "user_distinct_categories": [3, 3, 3, 3],
            "user_days_since_last": [2.0, 2.0, 2.0, 2.0],
            "item_prior_interactions": [10, 2, 6, 1],
            "item_engagement_rate": [0.8, 0.1, 0.5, 0.2],
            "item_quality_score": [0.9, 0.2, 0.7, 0.3],
            "item_price": [10.0, 90.0, 50.0, 20.0],
            "item_days_since_last": [1.0, 30.0, 5.0, 20.0],
            "has_seen_item": [False, True, False, False],
            "user_item_prior_interactions": [0, 3, 0, 0],
            "category_match": [True, False, True, False],
            "user_category_affinity": [0.75, 0.1, 0.6, 0.2],
            "retrieved_n_sources": [2, 1, 2, 1],
            "retrieved_best_rank": [3, 1, 2, 4],
            "relevance": [3, 0, 1, 0],
        }
    )


@pytest.fixture
def scaler(dataset):
    return MinMaxScaler.fit(dataset)


# --------------------------------------------------------------------------
# The frozen weights - guards for the two features deliberately excluded
# --------------------------------------------------------------------------


def test_item_price_carries_no_weight():
    """
    The generator does not use price to drive engagement or item sampling, so
    a price coefficient would assert something the data cannot support.
    """
    assert "item_price" not in HAND_WEIGHTS


def test_has_seen_item_carries_no_weight():
    """
    Repeat consumption is ~2% of events here. Hand-assigning a coefficient
    would pre-empt what the learned ranker should discover for itself.
    """
    assert "has_seen_item" not in HAND_WEIGHTS


def test_weights_sum_to_one():
    assert sum(HAND_WEIGHTS.values()) == pytest.approx(1.0)


def test_all_weights_are_positive():
    """Every weight must be defensible as 'more of this is better'."""
    assert all(weight > 0 for weight in HAND_WEIGHTS.values())


def test_weighted_features_all_exist_in_the_dataset(dataset):
    assert set(HAND_WEIGHTS) <= set(dataset.columns)


def test_category_match_is_the_heaviest_signal():
    """Mirrors the generator, where category dominates the engagement score."""
    assert HAND_WEIGHTS["category_match"] == max(HAND_WEIGHTS.values())


# --------------------------------------------------------------------------
# Scaling
# --------------------------------------------------------------------------


def test_scaler_maps_to_the_unit_interval(dataset, scaler):
    scaled = scaler.transform(dataset)

    for column in SCALED_FEATURES:
        assert scaled[column].min() >= 0.0
        assert scaled[column].max() <= 1.0


def test_scaler_clips_values_outside_the_fitted_range(dataset, scaler):
    """Applying train-fitted parameters to unseen data must not extrapolate."""
    extreme = dataset.copy()
    extreme["item_quality_score"] = [99.0, -99.0, 0.5, 0.5]

    scaled = scaler.transform(extreme)

    assert scaled["item_quality_score"].max() <= 1.0
    assert scaled["item_quality_score"].min() >= 0.0


def test_scaler_handles_a_constant_feature(dataset):
    """A feature with no spread carries no ranking information."""
    flat = dataset.copy()
    flat["item_engagement_rate"] = 0.4

    scaled = MinMaxScaler.fit(flat).transform(flat)

    assert (scaled["item_engagement_rate"] == 0.0).all()


def test_scaler_rejects_missing_columns():
    with pytest.raises(KeyError):
        MinMaxScaler.fit(pd.DataFrame({"user_id": [1]}))


def test_scaler_parameters_are_reused_not_refitted(dataset, scaler):
    """
    Fitting on the data being scored would let its own distribution influence
    its scores. The same scaler must produce different output on shifted data.
    """
    shifted = dataset.copy()
    shifted["item_quality_score"] = dataset["item_quality_score"] / 2

    assert not scaler.transform(shifted)["item_quality_score"].equals(
        scaler.transform(dataset)["item_quality_score"]
    )


# --------------------------------------------------------------------------
# Baseline A - retrieval order
# --------------------------------------------------------------------------


def test_retrieval_order_puts_rank_one_first(dataset):
    ranked = rank_dataset(dataset, RETRIEVAL_ORDER)

    assert list(ranked["retrieved_best_rank"]) == [1, 2, 3, 4]


def test_retrieval_order_score_is_the_negated_rank(dataset):
    assert list(score_retrieval_order(dataset)) == [-3.0, -1.0, -2.0, -4.0]


def test_retrieval_order_breaks_ties_deterministically():
    """With two sources emitting ranks 1..K, tied best_rank is the common case."""
    tied = pd.DataFrame(
        {
            "user_id": [1, 1, 1],
            "item_id": [30, 10, 20],
            "retrieved_best_rank": [1, 1, 1],
            "retrieved_n_sources": [1, 1, 2],
            "relevance": [0, 0, 0],
        }
    )

    ranked = rank_dataset(tied, RETRIEVAL_ORDER)

    # more corroborated first, then item_id ascending
    assert list(ranked["item_id"]) == [20, 10, 30]


# --------------------------------------------------------------------------
# Baseline B - hand weighted
# --------------------------------------------------------------------------


def test_hand_weighted_requires_a_scaler(dataset):
    with pytest.raises(ValueError, match="requires a scaler"):
        rank_dataset(dataset, HAND_WEIGHTED)


def test_hand_weighted_prefers_the_stronger_candidate(dataset, scaler):
    """Item 10 leads on every weighted signal, so it must rank first."""
    ranked = rank_dataset(dataset, HAND_WEIGHTED, scaler=scaler)

    assert ranked.iloc[0]["item_id"] == 10


def test_hand_weighted_ignores_price(dataset, scaler):
    """Changing price must not move the ranking at all."""
    baseline = rank_dataset(dataset, HAND_WEIGHTED, scaler=scaler)

    repriced = dataset.copy()
    repriced["item_price"] = [999.0, 1.0, 500.0, 2.0]

    assert list(rank_dataset(repriced, HAND_WEIGHTED, scaler=scaler)["item_id"]) == list(
        baseline["item_id"]
    )


def test_hand_weighted_ignores_has_seen_item(dataset, scaler):
    baseline = rank_dataset(dataset, HAND_WEIGHTED, scaler=scaler)

    flipped = dataset.copy()
    flipped["has_seen_item"] = [True, False, True, True]

    assert list(rank_dataset(flipped, HAND_WEIGHTED, scaler=scaler)["item_id"]) == list(
        baseline["item_id"]
    )


# --------------------------------------------------------------------------
# Baseline C - rank averaging
# --------------------------------------------------------------------------


def test_rank_average_is_scale_free(dataset):
    """
    Its defining property: any monotonic rescaling of a feature leaves the
    ordering untouched, so no normalisation is needed and no outlier can
    dominate.
    """
    baseline = rank_dataset(dataset, RANK_AVERAGE)

    rescaled = dataset.copy()
    rescaled["item_quality_score"] = dataset["item_quality_score"] * 1000
    rescaled["item_prior_interactions"] = dataset["item_prior_interactions"] * 50

    assert list(rank_dataset(rescaled, RANK_AVERAGE)["item_id"]) == list(
        baseline["item_id"]
    )


def test_rank_average_uses_only_the_declared_features(dataset):
    assert set(BORDA_FEATURES) <= set(dataset.columns)


def test_rank_average_returns_higher_is_better(dataset):
    """Negated internally so it matches the other baselines' convention."""
    scores = score_rank_average(dataset)

    best = dataset.loc[scores.idxmax(), "item_id"]
    assert best == 10


def test_rank_average_ranks_within_each_user():
    """Scores must not be contaminated across users."""
    two_users = pd.DataFrame(
        {
            "user_id": [1, 1, 2, 2],
            "item_id": [10, 11, 20, 21],
            "item_engagement_rate": [0.9, 0.1, 0.9, 0.1],
            "item_quality_score": [0.9, 0.1, 0.9, 0.1],
            "user_category_affinity": [0.9, 0.1, 0.9, 0.1],
            "category_match": [True, False, True, False],
            "item_prior_interactions": [10, 1, 10, 1],
            "retrieved_n_sources": [1, 1, 1, 1],
            "relevance": [1, 0, 1, 0],
        }
    )

    ranked = rank_dataset(two_users, RANK_AVERAGE)

    assert list(ranked[ranked["user_id"] == 1]["item_id"]) == [10, 11]
    assert list(ranked[ranked["user_id"] == 2]["item_id"]) == [20, 21]


# --------------------------------------------------------------------------
# Shared behaviour
# --------------------------------------------------------------------------


@pytest.mark.parametrize("baseline", [RETRIEVAL_ORDER, RANK_AVERAGE])
def test_ranking_is_deterministic(dataset, baseline):
    assert rank_dataset(dataset, baseline).equals(rank_dataset(dataset, baseline))


@pytest.mark.parametrize("baseline", [RETRIEVAL_ORDER, RANK_AVERAGE])
def test_ranking_does_not_depend_on_input_row_order(dataset, baseline):
    shuffled = dataset.iloc[::-1].reset_index(drop=True)

    assert list(rank_dataset(shuffled, baseline)["item_id"]) == list(
        rank_dataset(dataset, baseline)["item_id"]
    )


@pytest.mark.parametrize("baseline", [RETRIEVAL_ORDER, RANK_AVERAGE])
def test_ranking_preserves_every_row(dataset, baseline):
    ranked = rank_dataset(dataset, baseline)

    assert len(ranked) == len(dataset)
    assert set(ranked["item_id"]) == set(dataset["item_id"])


def test_unknown_baseline_is_rejected(dataset):
    with pytest.raises(ValueError, match="Unknown baseline"):
        rank_dataset(dataset, "vibes")

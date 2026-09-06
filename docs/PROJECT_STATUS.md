# Project Status

_Last updated: 2026-09-06_

A living record of what is built, what is in flight, what is known-broken, and what
comes next. Update this file as work lands — it is the fastest way to re-enter the
project after time away.

For what the project *is*, see [README.md](../README.md). This file is about
**where the work currently stands**.

---

## Quick start

Regenerate the dataset (deterministic — safe to re-run, overwrites `data/ranking.duckdb`):

```bash
uv run python -m ranking_platform.ingestion.generate_synthetic
```

Run the data-quality checks (exits 0 on success, 1 on any failure):

```bash
uv run python -m ranking_platform.validation.validate_data
```

Inspect the chronological split:

```bash
uv run python -m ranking_platform.splits.time_split
```

Run the tests:

```bash
uv run pytest
```

Both pipeline commands read and write paths relative to the working directory, so
run them from the repository root.

There is no server, API, scheduler, or dashboard yet. The project is currently a
two-step batch pipeline.

---

## Completed

Verified by execution on 2026-09-05, not assumed from reading the code.

- **Repository scaffold** — directory tree covering the full intended architecture.
  Note that most directories are still empty `.gitkeep` placeholders; the tree
  describes the destination, not the current state.
- **Synthetic data generation** — `src/ranking_platform/ingestion/generate_synthetic.py`.
  Three correlated tables with genuine learnable signal:
  - users sampled proportional to `activity_count`, so heavy users dominate
    interactions (realistic skew)
  - items sampled with category-affinity, quality, and popularity bias
  - labels derived from an engagement score, producing a realistic funnel
- **Reproducibility** — confirmed by regenerating all three tables in memory and
  comparing row-by-row against the on-disk database: **byte-identical**. Two
  in-process runs also produce identical frames. Independent seeds
  (`SEED`, `SEED+1`, `SEED+2`) mean changing `n_users` does not perturb the items table.
- **DuckDB persistence** — `save_to_duckdb()`, idempotent via `CREATE OR REPLACE`,
  creates the parent directory if missing.
- **Data-quality checks** — `src/ranking_platform/validation/validate_data.py`. 12 checks covering
  uniqueness, nulls, referential integrity, value ranges, and label/type consistency.
  All 12 currently pass.
- **Dependency management** — `uv` with a fully resolved `uv.lock` (13 packages).
- **Validation exit-code contract** — `validate_data.py` now exits 0 on success and 1 on
  any failure, so schedulers and CI can gate on it. Guards added for a missing database
  file and for missing tables, both producing an actionable message instead of a
  traceback. Connection is `read_only=True`: validation must never mutate what it
  inspects, and a writable `connect()` to a missing path would silently create an empty
  database rather than failing.
- **Failure paths proven** — the 12 checks were previously only ever run against clean
  data. Verified against a deliberately corrupted copy: injected a duplicate `user_id`,
  a negative `price`, and an invalid `label`, and confirmed 4 checks fire and the script
  exits 1. The checks demonstrably catch bad data.
- **Generator test suite** — 26 tests in `tests/unit/test_generate_synthetic.py` covering
  determinism, schema, value ranges, interaction semantics and DuckDB persistence.
  `test_generators_do_not_share_random_state` is a direct regression test for the
  shared-`rng` bug; a companion test asserts different seeds produce different data, so
  the determinism tests cannot pass vacuously. Persistence tests use `tmp_path` and never
  touch `data/ranking.duckdb`.
- **Validation test suite** — 26 tests in `tests/data/test_validation.py`. A `clean_db`
  fixture builds a small valid database under `tmp_path`; each test then breaks exactly one
  rule and asserts both the boolean result and the specific failure message, so a test
  cannot pass because some *other* check happened to fire. Covers all 12 checks (16
  violations, including both bounds of each range), the missing-database and
  missing-tables guards, the no-stray-file behaviour, and that validation leaves the
  database byte-identical. Verified sensitive by mutation: disabling the age check turned
  exactly the 3 dependent tests red and nothing else.
- **Time-aware split** — `ranking_platform.splits.time_split`. Global chronological
  train/validation/test split at 70/15/15 of *elapsed time*, never random and never per
  user. Cutoffs derived from the dataset window: train `t < 2025-05-07 00:03:24`,
  validation up to `2025-06-02 23:59:12`, test thereafter. Yields 7,041 / 1,487 / 1,472
  rows. Half-open intervals, so every row lands in exactly one split. Verified against an
  independent DuckDB SQL computation and by 26 tests, which were themselves verified by
  mutation: replacing the chronological assignment with a random split turns 8 tests red.
- **Three ranking baselines + minimal NDCG** — `ranking_platform.ranking.baselines` and
  `ranking_platform.evaluation.ndcg`. Baselines: retrieval-order (the null hypothesis),
  hand-weighted linear (frozen weights, min-max scaler fitted on train only), and Borda
  rank-averaging (scale-free). NDCG reported in both framings. Validation only — the test
  ranking dataset is never constructed. 49 tests; verified by mutation.
- **Point-in-time-correct ranking datasets** — `ranking_platform.features`.
  `windows.py` defines the history/cutoff/label windows; `build.py` produces one row per
  retrieved candidate with the agreed 15 features and a relevance grade. Train 82,853 rows /
  validation 84,048 / test 82,767, no nulls, all four grades present. Leakage audited:
  history stops strictly before each cutoff, label windows are disjoint, and no
  `has_seen_item` is ever True without support from the history window. 46 tests; verified
  by mutation — computing features over all time instead of the history window fails 12.
- **user_history removed from active retrieval, retained as a baseline** — decided on
  measurement, not intuition. `ranking_platform.candidates.pipeline` now distinguishes
  ACTIVE sources (popularity, preferred_category) from BASELINE sources (user_history).
  The implementation, its tests and its evaluation all stay; only its membership in the
  live pipeline changed. `compare_source_sets` makes the ablation reproducible rather
  than a one-off script.
- **Recall@K evaluation** — `ranking_platform.evaluation.recall` plus a runnable report
  in `ranking_platform.evaluation.candidate_report`. Reports macro recall (headline, every
  user weighted equally), micro recall (event-weighted), mean candidate-set size and how
  many users each source could actually serve. Users with ground truth but no candidates
  score 0 rather than being dropped, so a source cannot flatter itself by declining to
  serve part of the population. Evaluates against validation only; test stays sealed.
  21 tests, verified by mutation: dropping unserved users fails 2 tests, and swapping
  macro for micro fails 1.
- **Candidate generation** — `ranking_platform.candidates`. Three explainable strategies,
  each its own module, all returning the shared schema
  (`user_id`, `item_id`, `source`, `raw_score`, `source_rank`): global popularity,
  preferred-category, and user-history. A separate combiner unions them and deduplicates
  on `(user_id, item_id)` while preserving provenance (`sources`, `n_sources`,
  `best_rank`). Raw scores are deliberately never blended across sources — a popularity
  count and a category rank are not comparable, and weighing them is the ranker's job.
  Candidates are built from the training split only. 45 tests; verified by mutation, which
  also exposed and closed a real gap in the suite (`n_sources` counting rows rather than
  distinct sources was initially undetectable).
- **Package migration** — the active modules are now proper subpackages of the installed
  package: `ranking_platform.ingestion` and `ranking_platform.validation`, each with an
  explicit `__init__.py`. Previously they sat directly under `src/`, which the editable
  install puts on `sys.path` wholesale — meaning `ingestion` and `validation` were
  importable as *top-level* names and could collide with any similarly named distribution.
  Verified end to end: 26 tests pass, both modules run via `-m`, the `ranking-platform`
  entry point works, and `uv build` produces a wheel containing both subpackages.
  The inactive scaffold directories under `src/` were deliberately left in place; each
  will be absorbed when it becomes active.

### Verified data characteristics

| Table | Rows |
|---|---|
| `users` | 500 |
| `items` | 1,000 |
| `interactions` | 10,000 |

- **Label distribution:** view 6,245 (62.5%) / click 3,083 (30.8%) / purchase 672 (6.7%)
- **Timestamp range:** 2025-01-01 → 2025-06-29 (~180 days)
- **Coverage:** all 500 users and all 1,000 items appear in `interactions` — no cold-start entities
- **Exact duplicate `(user, item, timestamp)` rows:** 0
- **Repeated `(user, item)` pairs at different times:** 152 — realistic (users revisit items),
  but a deliberate decision is needed in the Silver layer about whether repeat views are
  signal or noise

---

## In progress

Nothing in flight. Next up is **learning-to-rank** (roadmap step 8).

---

## Not implemented

Nothing below exists in any form — the corresponding directories contain only `.gitkeep`.

**Planned (on the roadmap):**
tests · time-aware split · candidate generation · Recall@K evaluation ·
feature engineering / point-in-time correctness · ranking baseline · learning-to-rank ·
ranking metrics · inference API · monitoring / dashboard · CI / Docker

**Not planned unless separately decided:** see "Deferred by decision" below.

Scope check: of the 12 agreed roadmap steps, step 1 is complete.

---

## Known issues

### Resolved

- ~~**`validate_data()` never sets a non-zero exit code.**~~ Fixed: the `__main__` block
  now calls `sys.exit(0 if validate_data() else 1)`.
- ~~**Stale duplicate `generate_synthetic.py` at the repo root.**~~ Deleted, after
  confirming it was unreferenced (no imports, no entry point, no CI), had 1 commit against
  the `src/` version's 5, provided 1 of 4 functions, and was demonstrably
  non-reproducible (call 1 ≠ call 2 due to a module-level shared `rng`).

### Design gaps (not bugs, but they will not survive scale)

3. **Error handling is local, not systematic** — `validate_data.py` now guards its own
   preconditions, but there is still no project-wide error-handling or exception strategy,
   and `generate_synthetic.py` has none.
4. **No logging** — `print()` only. No levels, no structured output.
5. **`DB_PATH` hard-coded in two places** — `validate_data.py` and the
   `save_to_duckdb()` default. No config module, and no `.env.example` despite
   `.gitignore` anticipating one.
6. **No schema DDL, no primary/foreign keys, no indexes** — table schemas are inferred
   from pandas dtypes via `CREATE TABLE AS SELECT`. Referential integrity is *checked* by
   the validation script but not *enforced* by the database.
7. **Validation checks remain tautological against synthetic data** — e.g. the age 18–65
   check against `rng.integers(18, 66)`, or `price > 0` against a lognormal draw. They
   are now *proven* to fire on corrupted data by an automated suite that injects one
   violation per rule. They still cannot fail on data the current generator produces, which
   is expected: they earn their keep against real or externally sourced data.
8. **The dataset has no cold-start users** — all 500 users are sampled across the whole
   time window, so 100% of validation and test users (and 100% of their rows) have prior
   training history; only 1 of 757 test items is unseen. Evaluation is therefore clean,
   but this data **cannot exercise cold-start handling at all**. Every candidate generator
   built on it will always have user history available. Fixable later by giving users an
   arrival time in the generator. Recorded so the gap is not mistaken for a solved problem.
9. **`generate_interactions()` will not scale** — a 10,000-iteration Python loop doing an
   O(`n_items`) weighted sample each pass. Fine at current size; would need vectorizing
   before any substantially larger dataset.
10. ~~**`src/` import strategy is undecided.**~~ Resolved: the active modules are now
   proper subpackages of `ranking_platform` (see Completed).

### Not issues

- **No authentication** — correct; there is no service to authenticate against yet.
- **No external API calls** — correct, and a strength: the project is fully offline
  and reproducible.
- **README lists ~21 technologies against 3 installed dependencies** — correctly disclosed
  as "under active development" with an honest disclaimer about unmeasured claims. Keep
  that discipline.
- **No `TODO`/`FIXME` markers anywhere** — confirmed by grep. Unfinished work in this repo
  is marked by empty directories, not by comments.
- **Empty directories naming technologies we have not adopted** — `dbt/`, `orchestration/dagster/`,
  `infrastructure/terraform/` and similar are scaffold, not commitment. See
  "Deferred by decision" below.

---

## Roadmap

Agreed sequence. Each step is verifiable before moving on, and each builds only on what
already exists.

| # | Step | Status |
|---|---|---|
| 1 | Validation refactor | ✅ done |
| 2 | pytest tests | ✅ done |
| 3 | Time-aware split | ✅ done |
| 4 | Candidate generation | ✅ done |
| 5 | Candidate Recall@K evaluation | ✅ done |
| 6 | Feature engineering | ✅ done |
| 7 | Simple ranking baseline | ✅ done |
| 8 | Learning-to-rank | ← next |
| 9 | Ranking metrics | |
| 10 | Inference / API | |
| 11 | Monitoring / dashboard | |
| 12 | CI / Docker / docs | |

### 1. Validation refactor — ✅ done

Exit-code contract, precondition guards, `read_only` connection, stale root file removed.
Failure paths verified manually against a corrupted copy.

### 2. pytest tests — ✅ done

- **What:** Lock in the manual verification as automated tests. `tests/data/` for the
  validation checks (build small DuckDB fixtures with *deliberate* violations and assert
  each check fires); `tests/unit/` for the generator (determinism, shapes, value ranges,
  label/type consistency). Add `[tool.pytest.ini_options]` to `pyproject.toml`.
- **Files:** `tests/data/`, `tests/unit/`, `pyproject.toml`
- **Why now:** Zero tests is the largest credibility gap. The corrupted-copy proof from
  step 1 exists only in a terminal scrollback — until it is a test, it will regress.
  Tests must exist before any modeling code, or every later step is built on unverified
  ground.
- **Outcome:** 52 tests — 26 for the generator, 26 for the validation checks. No new
  dependencies. Verified by mutation, not just by passing: disabling a validation check
  turns exactly its dependent tests red.

### 3. Time-aware split — ✅ done

- **Outcome:** `src/ranking_platform/splits/time_split.py`. Boundaries are timestamps
  derived from the data window, not row-count quantiles, so the semantics stay
  "past predicts future" even when traffic volume is uneven. Verified:
  `max(train) < min(validation) < min(test)`, exact partition of all 10,000 rows,
  assignment depends only on a row's own timestamp (shuffling the input changes nothing),
  and boundary timestamps belong to the later split.

### 4. Candidate generation — ✅ done

- **What:** Explainable, inspectable candidate generators — popularity, preferred-category,
  user-history, and possibly similarity / collaborative candidates. Plain Python and SQL.
- **Files:** `src/models/retrieval/`
- **Why now:** This is stage 1 of the two-stage architecture. Heuristic generators are
  fully explainable, need no new dependencies, and produce the baseline that any learned
  retriever would later have to beat.
- **Outcome:** `src/ranking_platform/candidates/` — `schema.py` (shared contract),
  `popularity.py`, `preferred_category.py`, `user_history.py`, `combine.py`. At k=100 over
  500 users this yields 94,515 unique candidate pairs, a mean of 189 per user, of which
  11,545 were found by two sources and 450 by all three. Previously-seen items are **not**
  filtered yet; step 5's numbers will drive that decision.

### 5. Candidate Recall@K evaluation — ✅ done

Preliminary measurement taken before implementation, to be confirmed by the real
evaluator (validation split, macro-average over 467 users, 1000-item catalogue):

| K | popularity | pref_category | user_history | combined | avg #candidates |
|---:|---:|---:|---:|---:|---:|
| 10 | 0.010 | 0.019 | 0.019 | 0.043 | 27 |
| 50 | 0.066 | 0.099 | 0.024 | 0.157 | 101 |
| 100 | 0.127 | 0.184 | 0.024 | 0.276 | 189 |
| 200 | 0.218 | 0.341 | 0.024 | 0.493 | 362 |
| 400 | 0.440 | 0.346 | 0.024 | 0.637 | 523 |

Three things to expect. Category beats popularity, which is consistent with the generator
weighting `category_match` at 2.5 against quality 1.0 and popularity 0.75 — seeing it
confirmed is evidence the pipeline is wired correctly. `preferred_category` plateaus at
~0.346 because a category holds only ~200 items, so once all of them are retrieved recall
cannot grow; that ceiling is a real property of the strategy. `user_history` is flat at
0.024 because only 32 of 1,483 validation events (2.2%) repeat a training item.

Combined recall must always be reported next to average candidate-set size. A union of
three top-K lists is up to 3x larger than any single source's, so higher recall at the
same K is not a like-for-like win — the honest axis is recall per unit of retrieval cost.

#### Original plan

- **What:** Measure Recall@K for each generator and for their union.
- **Files:** `src/models/evaluation/`
- **Why now:** Retrieval must be judged on its own terms before ranking is layered on top.
  Recall@K answers the only question that matters at this stage: *did the true item survive
  into the candidate set?* If it did not, no ranker can recover it — retrieval sets a hard
  ceiling on final quality.
- **Blockers:** Step 4.
- **Verify:** Recall@K reproduces exactly given the seed; union recall ≥ each individual
  generator.

### 6. Feature engineering — ✅ done

- **What:** User, item, and user×item features from time-windowed aggregations that look
  **only backwards** from each interaction's timestamp (point-in-time correctness).
  Includes converting the retired `user_history` signal into features: whether the user has
  seen the item before, and prior interaction counts.
- **Files:** `src/features/`
- **Why now:** The ranker consumes these. Highest-signal engineering work in the project.
- **Blockers:** Step 3.
- **Verify:** Explicit leakage tests — no feature for a row at time `T` may incorporate any
  interaction at time `>= T`.

### 7. Simple ranking baseline — ✅ done

- **What:** A transparent, non-learned scorer over the candidate set (e.g. weighted
  feature combination or logistic regression).
- **Files:** `src/models/ranking/`
- **Why now:** Establishes the number that learning-to-rank must beat. Without it, "the
  model works" is unfalsifiable.
- **Blockers:** Steps 5, 6.
- **Verify:** Step 9.

### 8. Learning-to-rank

- **What:** A learned ranker over the same candidates and features.
- **Files:** `src/models/ranking/`
- **Why now:** Only worth adding once there is a baseline to measure against and features
  worth learning from.
- **Blockers:** Step 7. **Will require a new dependency — to be discussed before adding.**
- **Verify:** Step 9, against the step 7 baseline.

### 9. Ranking metrics

- **What:** NDCG@K, MAP, MRR over the test split.
- **Files:** `src/models/evaluation/`
- **Blockers:** Steps 7, 8.
- **Verify:** Metrics reproduce exactly given the seed; learned ranker beats baseline.

### 10. Inference / API

- **What:** Serve the retrieval → ranking path end-to-end.
- **Files:** `src/api/`
- **Blockers:** Steps 4–9. **New dependency — to be discussed.**

### 11. Monitoring / dashboard

- **Files:** `src/monitoring/`, `dashboard/streamlit_app/`
- **Blockers:** Step 10. **New dependency — to be discussed.**

### 12. CI / Docker / docs

- **Files:** `.github/workflows/`, `docker/`, `docs/`
- **Blockers:** Step 2 at minimum (CI needs tests worth running).

---

## Retrieval source membership

Sources are admitted to the active pipeline on evidence, and removed the same way.

| Source | Status | Reason |
|---|---|---|
| `popularity` | **active** | Non-personalised baseline; overtakes category at large K |
| `preferred_category` | **active** | Strongest source up to K=200; saturates at 0.346 |
| `user_history` | baseline only | Negligible unique contribution at realistic K |

### The user_history ablation

Combined retrieval with and without `user_history`, macro recall on validation:

| K | recall with | recall w/o | abs loss | rel loss | cand with | cand w/o | saved |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | 0.0426 | 0.0251 | 0.0175 | 41.1% | 26.9 | 18.0 | 33.1% |
| 25 | 0.0856 | 0.0660 | 0.0196 | 22.9% | 57.6 | 45.0 | 21.8% |
| 50 | 0.1574 | 0.1439 | 0.0135 | 8.6% | 101.4 | 90.0 | 11.3% |
| 100 | 0.2763 | 0.2656 | 0.0107 | 3.9% | 189.2 | 179.9 | 4.9% |
| 200 | 0.4927 | 0.4868 | 0.0059 | 1.2% | 362.2 | 355.9 | 1.7% |
| 400 | 0.6369 | 0.6340 | 0.0029 | 0.5% | 523.5 | 519.5 | 0.8% |

Of the 1,888 `(user, item)` pairs that only `user_history` proposes, **6** appear in the
validation ground truth, against 1,483 ground-truth items overall.

**The honest caveat.** At very small K the source does earn its cost: at K=10 removing it
loses 41% of relative recall for a 33% candidate saving, and it wins on recall-per-candidate
at K=10 and K=25. But absolute recall there is ~0.04, far below any usable operating point,
so that regime does not drive the decision. At K>=50 the active-only pipeline is both
cheaper *and* more efficient per candidate.

**Not deleted.** The module, its 26 tests and its evaluation row all remain. Knowing how
much a strategy does *not* help is a result; deleting it would leave no record and invite
the same idea to be re-argued later. Its signal moves to step 6 as ranking features
(has this user seen this item, prior interaction counts), where sparse history is a
legitimate feature even though it is a poor retriever.

---

## Ranking dataset construction

A ranking dataset is a snapshot at one instant: look back to build features, forward to
observe what happened.

    [-------- history --------)  T  [-------- labels --------)

**T is a property of the window, not the row.** Every candidate in a dataset shares it.
This is forced — a negative candidate is an item the user never interacted with, so it has
no timestamp to anchor a cutoff to. It also matches production: at time T you produce
recommendations, then observe the following period.

| Dataset | History window | Cutoff T | Label window |
|---|---|---|---|
| TRAIN | 98d before T | 2025-04-10 00:07:36 | → 2025-05-07 (26d) |
| VALIDATION | 98d before T | 2025-05-07 00:03:24 | → 2025-06-02 (26d) |
| TEST | 98d before T | 2025-06-02 23:59:12 | → 2025-06-29 (26d) |

The training label window is carved from the **end of the original training split**, sized
to match the validation horizon, so all three datasets pose the same 26-day problem and no
validation or test event is ever a training label. Test history includes the validation
period — correct, since at final evaluation all prior data really is available. Test
*labels* stay sealed.

### Fixed 98-day lookback

History is a fixed window, not everything-before-T. 98 days is the most history available
at the earliest cutoff, so using it everywhere keeps the three datasets comparable:

| History | user_prior (expanding) | user_prior (fixed 98d) |
|---|---|---|
| TRAIN | 11.1 | 11.0 |
| VALIDATION | 14.1 | 10.9 |
| TEST | 17.1 | 10.8 |
| **drift** | **+53.8%** | **+1.3%** |

With expanding history, "16 prior interactions" would mean a heavy user at training time
and an average one at test time — train/serve skew that degrades a model quietly.
**This value is locked and must not be tuned against test performance.**

### Relevance grades

`0` no interaction · `1` view · `2` click · `3` purchase — the maximum grade when a pair
appears several times in the label window. The offset exists because `interactions.label`
already uses 0 for "view"; without it, "viewed" and "ignored" would collide.

### The 15 features

| Group | Features |
|---|---|
| user | `user_prior_interactions`, `user_engagement_rate`, `user_distinct_categories`, `user_days_since_last` |
| item | `item_prior_interactions`, `item_engagement_rate`, `item_quality_score`, `item_price`, `item_days_since_last` |
| user-item | `has_seen_item`, `user_item_prior_interactions`, `category_match`, `user_category_affinity`, `retrieved_n_sources`, `retrieved_best_rank` |

`has_seen_item` and `user_item_prior_interactions` are the carried-forward `user_history`
signal. They are also the highest-leakage-risk features in the set: computed over all time
they report that the user has already seen the very item whose interaction is being
predicted. Both are covered by dedicated point-in-time tests.

---

## Step 7 results — validation only

Candidate-set NDCG (pure reordering skill, retrieval held fixed) — **headline**:

| Baseline | NDCG@10 | NDCG@25 | NDCG@50 | users scored |
|---|---:|---:|---:|---:|
| retrieval_order (floor) | **0.0355** | 0.0539 | 0.0813 | 271/467 |
| hand_weighted | 0.0299 | 0.0651 | **0.1075** | 271/467 |
| rank_average | 0.0353 | **0.0687** | 0.1043 | 271/467 |

Retrieval-aware NDCG (end-to-end, capped by Recall@K):

| Baseline | NDCG@10 | NDCG@25 | NDCG@50 | users scored |
|---|---:|---:|---:|---:|
| retrieval_order | 0.0111 | 0.0161 | 0.0260 | 467/467 |
| hand_weighted | 0.0114 | 0.0222 | **0.0375** | 467/467 |
| rank_average | **0.0131** | **0.0240** | 0.0359 | 467/467 |

### What these numbers say

**The floor wins at K=10.** `hand_weighted` (0.0299) scores *below* doing nothing
(0.0355) at the tightest cutoff. Reordering only starts paying off at K=25 and above.
Recorded rather than smoothed over: at the operating point a real product would care about
most, the hand-designed baseline is a regression.

**The weights bought almost nothing.** `rank_average` uses no weights, no scaling and no
knowledge of the generator, yet matches or beats `hand_weighted` at K=10 and K=25. Since
the hand weights were *derived from the generator's own engagement formula*, that is a
strong hint the signal is mostly ordinal — knowing the exact coefficients adds little
beyond knowing the direction.

**Only 58% of users are scoreable.** 271 of 467 users have at least one relevant item
among their retrieved candidates; the other 196 have none, so there is nothing for a
ranker to order correctly and candidate-set NDCG is undefined for them. This is a
different quantity from Recall@K, which separately measures the *fraction of a user's
relevant items* that retrieval found. A user who has four relevant items and retrieves
one counts as scoreable here while contributing 0.25 to recall, so neither number can be
derived from the other. Both point at the same underlying limit — items retrieval never
proposed cannot be recovered by ranking — which is why the two NDCG framings are reported
separately.

### Frozen hand weights

| Weight | Feature | Derivation |
|---:|---|---|
| 0.30 | `category_match` | generator's 0.45 match term, split across stated… |
| 0.15 | `user_category_affinity` | …and revealed preference |
| 0.30 | `item_quality_score` | generator's 0.35 quality term |
| 0.10 | `item_engagement_rate` | generator's 0.20 popularity term, split across… |
| 0.10 | `item_prior_interactions` | …empirical demand |
| 0.05 | `retrieved_n_sources` | cross-source corroboration |

Frozen before any validation run and **not tuned against validation results**.

`item_price` is deliberately absent: the generator uses price in neither the engagement
score nor item sampling, so a price coefficient would assert something the data cannot
support. `has_seen_item` is deliberately absent: repeat consumption is 2.2% of events, and
hand-assigning a coefficient would pre-empt what the learned ranker should discover. Both
exclusions are guarded by tests.

**Caveat on record:** deriving weights from the generator gives this baseline an advantage
it could not have in production. It makes B a harder bar for step 8, but "hand-designed
beat the learned model" would be an artifact of that advantage, not a transferable result.

---

## Deferred by decision

The following are **not established requirements**. They appear in the README technology
list and as empty scaffold directories, but a directory name is not a commitment. Each is
an optional design decision to be discussed on its merits, and adopted only where it
materially improves the ranking system:

two-tower models · FAISS · Feast · Redis · MLflow · MovieLens 32M · LightGBM ·
Prometheus / Grafana · cloud infrastructure (Terraform) · dbt · Dagster ·
PySpark / Databricks / Delta Lake

The project keeps its production-style direction. Complexity gets added where it earns its
place, not because a folder exists.

---

## Architecture decisions on record

Brief rationale for choices already made, so they are not re-litigated later.

- **DuckDB** — embedded columnar OLAP database ("SQLite for analytics"). Runs in-process
  with no server to operate, stores data column-wise (fast analytical scans), and supports
  full SQL including window functions and CTEs. Gives real SQL and real analytical
  performance with zero ops overhead.
  _Remove it and:_ you fall back to pandas, losing SQL as a demonstrated skill and losing
  persistence between scripts.

- **Synthetic data first** — fast (~2s to generate), fully deterministic (ground truth is
  known because the generating process is authored), and offline (no download, no license,
  no CI flakiness). Building against data whose generating process is known makes it
  possible to tell a broken pipeline from a hard dataset. Adopting any real-world dataset
  is a separate, later decision.

- **Per-generator seeds (`SEED`, `SEED+1`, `SEED+2`)** — independent streams, so changing
  one table's size does not perturb another. Without reproducibility you cannot distinguish
  "the model improved" from "the sample was luckier," and every comparison becomes noise.

- **`numpy.random.default_rng` over `np.random.seed`** — returns an isolated `Generator`
  rather than mutating hidden global state that any library can also touch. The deleted
  root `generate_synthetic.py` was a live demonstration of what goes wrong when a generator
  is shared instead of scoped: its *first* call matched the fixed version exactly, and only
  the second call diverged — the kind of bug a quick manual test will not surface.

- **"Assert zero bad rows" validation pattern** — every check is a query that must return
  0. This is the same idiom dbt tests and Great Expectations use, arrived at independently.

- **Validation connects `read_only=True`** — validation must never mutate what it inspects.
  It also closes a real footgun: a writable `duckdb.connect()` on a missing path silently
  *creates* an empty database, so a mistyped path or a not-yet-generated database would
  leave a stray file behind and produce a confusing downstream error instead of a clear one.

- **Complexity only where it earns its place** — the README technology list and the empty
  scaffold directories describe a possible destination, not a set of requirements. Each
  heavyweight component is adopted only when a concrete need for it exists. See
  "Deferred by decision".

---

## Maintaining this file

Update it when work lands, not in a batch later. Specifically:

- Move items from **In progress** → **Completed** as they are committed
- Delete entries from **Known issues** as they are fixed, and add new ones as found
- Tick off roadmap priorities and re-order remaining ones if dependencies shift
- Refresh the `Last updated` date

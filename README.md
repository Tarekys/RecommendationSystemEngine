# Movie/Items Recommender System — Designing ML Systems

## Overview

This project is a personalized movie recommender built step by step following a machine-learning systems course (Ch1–Ch5). The task is framed as **personalized top-K movie ranking**: given a user's rating history and movie metadata (mainly genres and release year), estimate a relevance score for every eligible movie and return the top K recommendations, excluding movies the user has already rated in training.

Two objectives from the problem framing drive the design choices throughout the project:

- **Personalization from history and metadata.** Recommendations must reflect each user's past ratings together with movie metadata, not just global popularity.
- **Item cold-start support.** Newly added movies have no rating history, so the system must still be able to score and rank them from content metadata alone. This is treated as a first-class evaluation slice, not an afterthought.

Because the dataset contains explicit ratings rather than viewing behaviour, **high ratings (≥4) are used as a proxy for preference**. Evaluation is therefore built around ranking quality on future data: **Recall@10** (currently implemented) and NDCG@10 (planned), on a **time-based split**, with cold-start movies evaluated separately.

## Project nature and status

This is an **educational project** whose purpose is to apply recommendation techniques and algorithms end-to-end — data engineering, feature engineering, leakage-safe evaluation, and model experimentation — in the order a production system would require them. It is not yet a production service: there is currently no online serving, ANN index, scheduled retraining, or monitoring. Those are documented below as the roadmap once the offline baselines and the neural model are solid.

## What has been implemented

### Ch2 — Data engineering(in order)

**Sources.** MovieLens 1M (1,000,209 ratings, 3,883 movies, 6,040 users) loaded from local CSV files under `datasets/archive/`. The raw files are never modified; all cleaning produces separate processed tables.

**Quality checks and findings.** Row counts, nulls, duplicate rows/IDs, rating range, and referential consistency between tables were verified (the dataset is intrinsically clean). Two structural findings matter downstream:

- 69 movie IDs in the 1–3952 range correspond to no movie (test/duplicate entries removed by the dataset creators; no ratings reference them).
- 177 catalog movies have no ratings at all — they are kept deliberately, as the cold-start slice of the catalog.

**Processing.** Timestamps (seconds since epoch) converted to UTC datetimes; release year extracted from titles plus a year-free `title_clean`; pipe-separated genres split into `genres_list` (18 genres); user age/occupation codes decoded to labels while keeping the original codes; `zip_code` preserved as text to retain leading zeros; a `has_ratings` flag derived per movie.

**Storage (ETL Load).** Cleaned tables are stored twice, for two different access patterns, after measuring both:

- **PostgreSQL** (staging tables loaded and validated first, then atomically swapped into final tables with primary keys, foreign keys, a rating CHECK constraint, and indexes) — 3883 / 6040 / 1000209 rows verified after load.
- **Parquet snapshots** under `datasets/processed/` (zstd-compressed) — measured at ~7MB total versus ~112MB of PostgreSQL tables (heap + indexes) for the same data, which is why Parquet is the preferred static/training snapshot and PostgreSQL remains the relational/serving store. Extract and Transform happen in the notebook; Load is the `to_sql` / `to_parquet` step just described.

### Ch3 — Feature engineering(in order)

- **Entity feature tables** `users_features` (6040×8) and `movies_features` (3883×9), saved as Parquet, with every categorical value remapped to contiguous indices for embedding layers and index **0 reserved for PAD/UNK**. Vocab sizes including PAD: user 6041, movie 3884, age 8, gender 3, occupation 22, genre 19, year-bucket 11. `zip_code` is dropped from the model features (high-cardinality noise).
- **Interaction features** derived per rating row: user/movie rating counts and means, rating year/month, movie age at rating, and a user–genre affinity score. These were computed on the full data for exploration; before any model training use they must be **recomputed from the training split only** (leakage control, deferred to Ch4's training-data step).
- **Standalone embedding layers** in PyTorch for every categorical feature (user/movie 32-dim, genre `EmbeddingBag` mean 16-dim, year bucket 8-dim, occupation 8-dim, age 8-dim, gender 4-dim), each verified for shape and zero padding rows.

### Ch4 — Training data

- **Temporal split 80/10/10 by timestamp** (train 800,167 / val 100,021 / test 100,021 interactions), with an `is_cold_movie` flag for movies unseen in training (17 cold interactions in val, 98 in test across 33 unique movies).
- **Labeling:** relevance = `rating ≥ 4`.
- **Negative sampling:** for each positive training interaction, one uniformly sampled catalog movie the user has never rated (seed 42), giving a balanced 926,040-row training set (463,020 positive / 463,020 negative), joined to feature indices and saved as `samples_features.parquet` (including flattened genre indices + offsets ready for `EmbeddingBag`). Unobserved items are **not** treated as negatives anywhere else.

### Ch5 — Experiments (in order)

All experiments share the same protocol: full-catalog ranking (3,883 movies minus train-seen), Recall@10, configuration chosen on validation, test evaluated once.

1. **Popularity baseline** — rank by training rating counts. Val 0.0581 / Test 0.0463. Sanity floor: every user gets recommendations.
2. **Item-based Collaborative Filtering** — cosine item–item neighbours (top-50 precomputed with `NearestNeighbors`), scoring candidates by similarity to the user's positively rated train movies. Neighbour count tuned on validation (10/20/50). Raw cosine best (20 neighbours) val 0.0250; **adjusted cosine** (user-mean centred, after fixing the sparse-mean bug described below) best (10 neighbours) **val 0.0316 / test 0.0520**.
3. **Two-Tower DNN** (PyTorch, GPU) — user tower (ID + age/gender/occupation embeddings → MLP 52→128→128→64) and movie tower (ID + genre `EmbeddingBag` mean + year-bucket embeddings + standardized year → MLP 57→128→128→64), dot-product score plus user/item biases, `BCEWithLogitsLoss` on the sampled dataset, Adam (lr 1e-3, weight decay 1e-4), batch 256, dropout 0.1, best-val checkpoint over 10 epochs. Result: **val 0.0701 / test 0.0593** — the first method that beats popularity on *both* periods.

| Method | Val Recall@10 | Test Recall@10 |
|---|---:|---:|
| Popularity | 0.0581 | 0.0463 |
| Item-based CF (adjusted, 10 neighbours) | 0.0316 | 0.0520 |
| Two-Tower DNN | **0.0701** | **0.0593** |
| Two-Tower + cold-start fix (ID-dropout) | 0.0669 | 0.0569 |

## Evaluation protocol

All reported numbers follow one honest, leakage-free protocol designed to estimate real future performance rather than optimistic in-sample fit:

- **Temporal split (80/10/10):** interactions are ordered by `timestamp` and split chronologically (train 800,167 / val 100,021 / test 100,021), so evaluation always happens on data from the future relative to training.
- **Train-only fitting:** similarities, counts, means, and embeddings are computed exclusively from the training period. No validation or test rating influences any recommendation.
- **Validation for selection only:** neighbour counts and the best epoch/checkpoint are chosen on validation Recall@10.
- **Test touched once:** the test split is used only for the final reported number of the already-selected configuration.
- **Full-catalog ranking:** every method ranks the full catalog (3,883 movies) per user, excluding movies already rated in training, and recommendations are scored with macro-averaged Recall@10 against held-out positives (`rating ≥ 4`). This is intentionally much harder than ranking within a small held-out subset, and is why absolute values are low.
- **Cold-start reported separately:** movies unseen in training are flagged (`is_cold_movie`) and evaluated as their own slice.

Known limitation: Recall@10 ignores recommendation order within the top 10; NDCG@10 is planned to complement it.

## Known problems and next steps

- **Item cold-start is still 0.0000.** A dedicated fix (ID-dropout p=0.3 during training + masking unseen movie IDs to PAD at evaluation) lowered overall recall slightly and did not lift cold recall: cold movies also appear as sampled negatives in training, their genre/year signal is generic, and a global Top-10 over the full catalog is dominated by warm popular items. Next attempts: exclude train-unseen movies from negative sampling, an auxiliary content-only loss, and/or a restricted-candidate cold diagnostic.
- **Temporal instability:** Item-CF loses to popularity on validation but wins on test — single-period comparisons are fragile; the Two-Tower winning both periods is the more trustworthy signal.
- **Not yet implemented:** NDCG@10 (planned in Ch1), a history-sequence user tower (currently ID + demographics only), title-text embeddings (deferred), and full production concerns (online serving with an ANN index, scheduled retraining, monitoring, diversity re-ranking beyond excluding seen items).
- Interaction aggregates must be recomputed train-only before being used as model inputs (see Ch3 note above).

## Running the project

**Prerequisites:** Python 3.11 in a virtual environment. A GPU is optional (the Two-Tower training used an RTX 4050 6GB; the model is small enough to also run on CPU, only slower).

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```



**Run.** Open and run `notebooks/expermintes.ipynb` top-to-bottom. Ch2 loads the CSVs and writes the processed Parquet snapshots (`datasets/processed/`); later chapters load those snapshots, so a fresh kernel should start from the top (or from the Ch3 reload cell once the snapshots exist). The main path needs no database.

**Optional PostgreSQL step.** The DB-storage cells need a running PostgreSQL: create a database, copy `notebooks/.env.example` to `notebooks/.env`, and set `DATABASE_URL=postgresql+psycopg://<user>:<password>@<host>:<port>/<database>` matching your server (never hard-code credentials in code).

# OTTO â€” Multi-Objective E-commerce Recommender System

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![LightGBM](https://img.shields.io/badge/Ranking-LightGBM-269C49) ![DuckDB](https://img.shields.io/badge/Data-DuckDB-FFF000?logo=duckdb&logoColor=black) ![Kaggle](https://img.shields.io/badge/Kaggle-Private%200.57141-20BEFF?logo=kaggle&logoColor=white)

## Overview

An end-to-end recommendation system for large-scale e-commerce, developed using the [Kaggle OTTO Multi-Objective Recommender System](https://www.kaggle.com/competitions/otto-recommender-system) dataset. The system predicts which products a user is likely to click, add to their cart, or purchase next, based on their session history.

The final V5 solution combines collaborative filtering, sequential behavior, product embeddings and gradient-boosted learning to rank. It is designed to process the full training dataset on Kaggle CPU infrastructure without requiring Google Drive.

## Key results

| Metric | Result |
|---|---:|
| Training interactions | 216,716,096 |
| Test sessions | 1,671,803 |
| Submission rows | 5,015,409 |
| Engineered features (V5) | 53 |
| Maximum candidates per objective | 400 |
| Public Weighted Recall@20 | **0.57206** |
| Private Weighted Recall@20 | **0.57141** |
| Relative private-score improvement over initial V2 | **4.65%** |

## System architecture

![OTTO V5 recommendation architecture](images/architecture.jpeg)

The pipeline uses a two-stage retrieval and ranking architecture: candidate generation narrows the product search space, and specialized rankers select the final recommendations.

### 1. Data processing

- Convert raw JSONL interaction logs to Parquet for efficient analytical processing.
- Use DuckDB and partitioned operations to limit memory pressure.
- Preserve session identifiers, product identifiers, timestamps and interaction types.
- Establish chronological validation to separate historical signals from future labels.

### 2. Candidate generation

Five co-visitation matrices capture click, cart, order, global co-occurrence and sequential transition signals. Temporal weighting prioritizes relevant interactions. Word2Vec learns product representations from interaction sequences, while FAISS provides approximate nearest-neighbor retrieval.

The V5 candidate generator combines these sources with session history (up to 40 recent events), behavioral signals, adaptive source selection and popularity normalization. The normalization is inspired by collaborative filtering and is not an exact implementation of BM25. Up to 400 products are retained per recommendation objective.

### 3. Feature engineering

The final configuration uses 53 features spanning:

- Behavioral signals: interaction counts, recency, repeat interactions and previous cart/order positions.
- Temporal signals: session ordering and recent product popularity.
- Collaborative signals: target-specific co-visitation, global similarity and sequential transitions.
- Embedding signals: Word2Vec similarity and popularity-adjusted retrieval scores.
- Statistical signals: product popularity and candidate-source support.

### 4. Learning to rank

Three LightGBM LambdaMART rankers specialize in clicks, carts and orders. Candidates are grouped by session for ranking, and early stopping uses NDCG@20 on a separate validation subset. Earlier experiments included XGBoost and reciprocal rank fusion (RRF); the final V5 uses LightGBM alone.

### 5. Inference and submission

Batch inference and partial top-k selection produce up to 20 unique recommendations for each session and interaction type. The submission is checked against the official test identifiers before evaluation on Kaggle.

## Evaluation methodology

The competition metric is Weighted Recall@20, calculated as:

$$
\mathrm{WeightedRecall@20}=0.10R_{clicks}+0.30R_{carts}+0.60R_{orders}
$$

For each objective, recall aggregates the number of relevant products retrieved in the top 20 across sessions, divided by the sum of the per-session ground-truth counts capped at 20.

Local evaluation also measures candidate coverage at different retrieval depths, which provides an upper bound on the recall achievable by ranking those candidates. Training, early stopping and final local evaluation use separate session subsets.

## Experimental results

| Version | Public score | Private score |
|---|---:|---:|
| V2 â€” Colab | 0.54693 | 0.54601 |
| V2 â€” Kaggle | 0.54697 | 0.54662 |
| V3 â€” Kaggle | 0.55875 | 0.55751 |
| V4 â€” Kaggle | 0.56785 | 0.56648 |
| **V5 â€” Kaggle** | **0.57206** | **0.57141** |

### Candidate coverage â€” V5

| K | Clicks | Carts | Orders | Weighted coverage |
|---:|---:|---:|---:|---:|
| 50 | 0.489497 | 0.391044 | 0.650480 | 0.556551 |
| 100 | 0.572644 | 0.433129 | 0.673561 | 0.591340 |
| 200 | 0.624721 | 0.474914 | 0.696343 | 0.622752 |
| 300 | 0.638298 | 0.494683 | 0.705336 | 0.635436 |
| 400 | 0.649375 | 0.505317 | 0.712530 | 0.644051 |

The V5 achieves a weighted candidate coverage of approximately 64.41% at K=400. Cart prediction remains the most challenging retrieval objective.

![Kaggle submission results](images/kaggle_score.jpeg)

All reported Kaggle scores were obtained through late submissions after the competition deadline. They are evaluated test scores, not an official competition rank. Local and Kaggle scores refer to different evaluation sets.

## Repository structure

```text
otto-recommender-system/
â”œâ”€â”€ notebooks/
â”‚   â””â”€â”€ OTTO_Multi_Objective_Recommender_System.ipynb
â”œâ”€â”€ results/
â”‚   â”œâ”€â”€ results.csv
â”‚   â””â”€â”€ candidate_coverage.csv
â”œâ”€â”€ images/
â”‚   â”œâ”€â”€ architecture.png
â”‚   â””â”€â”€ kaggle_score.png
â”œâ”€â”€ README.md
â”œâ”€â”€ requirements.txt
â””â”€â”€ .gitignore
```

## Getting started

### Dataset

Obtain the official files from the [OTTO competition data page](https://www.kaggle.com/competitions/otto-recommender-system/data): `train.jsonl`, `test.jsonl`, and `sample_submission.csv`. The dataset is not redistributed in this repository.

### Run on Kaggle (recommended)

1. Import the notebook from `notebooks/` into Kaggle Notebooks.
2. Attach the official OTTO competition dataset using **Add Input**.
3. Select CPU (no accelerator). Enable Internet if missing dependencies need to be installed.
4. Run the notebook from the beginning using **Save Version â†’ Save & Run All (Commit)**.
5. Retrieve evaluation files and predictions from `/kaggle/working/OTTO/run_100pct_v5/`.

The default configuration uses 100% of the training sessions, 400 candidates per objective and LightGBM only. Set `RUN_SUBMISSION = False` to run local evaluation without generating the full test submission.

### Dependencies

```bash
pip install -r requirements.txt
```

This installs the project dependencies. The notebook is designed for Kaggle paths; local execution requires adapting the dataset and output paths. Dependency versions are not pinned, so exact numerical reproducibility across environments is not guaranteed.

## Technology stack

| Area | Tools |
|---|---|
| Programming and data analysis | Python, NumPy, Pandas |
| Data engineering | DuckDB, PyArrow, Parquet |
| Representation learning | Gensim, Word2Vec |
| Vector retrieval | FAISS HNSW |
| Ranking | LightGBM LambdaMART |
| Previous experiments | XGBoost, RRF |
| Execution | Kaggle Notebooks, Google Colab |

## Limitations and future work

- Candidate retrieval limits the maximum achievable recall; cart coverage offers considerable room for improvement.
- Full-scale CPU inference is computationally expensive.
- The final models are not retrained on the held-out validation period before submission.
- Intermediate checkpoints are local to the execution environment and are not guaranteed to persist across separate Kaggle commits.
- Future experiments could explore BM25-style collaborative filtering, behavior-specific embeddings and more efficient inference.

## Author

**Bilal Khallabi** â€” [GitHub profile](https://github.com/Bilal51002)

## Acknowledgments

The dataset and evaluation framework are provided by OTTO and Kaggle. Dataset access and use remain subject to the competition rules.


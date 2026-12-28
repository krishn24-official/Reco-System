# reco-system

A movie recommender that compares five approaches on the same held-out data
([MovieLens latest-small](https://grouplens.org/datasets/movielens/latest/): 610 users, 9,742 movies, 100,836 ratings).

## Results

| Model | Recall@10 | NDCG@10 | Coverage |
|---|---|---|---|
| Popularity (baseline) | 0.079 | 0.081 | 0.9% |
| Content-based (TF-IDF on genres, decade, tags) | 0.014 | 0.013 | 16.4% |
| Item-item collaborative filtering | 0.127 | 0.116 | 5.6% |
| ALS matrix factorization | **0.136** | **0.123** | 5.5% |
| Hybrid (80% ALS, 20% content) | 0.134 | 0.120 | 5.8% |

- **Recall@10**: how many of the movies a user later liked appear in the top 10, divided by the most that could fit.
- **NDCG@10**: the same idea, with more credit for hits near the top.
- **Coverage**: the share of the catalogue recommended to at least one user.

ALS clearly beats popularity and content-based. Its lead over item-item CF is too close to call:
+0.007 NDCG@10, with a 95% interval of -0.001 to +0.015 across 591 test users.

The hybrid does not improve accuracy: it trails ALS by 0.0025 NDCG@10 (interval -0.0006 to +0.0056), for slightly
more coverage. Tuning also found no content weight that beats plain ALS, so ALS stays the default. The hybrid's use
is with movies nobody liked, which ALS cannot place at all.

## Usage

Needs [uv](https://docs.astral.sh/uv/). The dataset downloads on first run.

```
uv run reco recommend Interstellar Inception "Matrix, The"
uv run reco similar "Toy Story" --model content
uv run reco serve           # web demo at http://localhost:8000
uv run reco evaluate
uv run reco tune als        # or: itemknn, hybrid (takes a few minutes)
uv run pytest
```

In the web demo you pick movies you like and switch between the five models. Each suggestion shows which other
models also chose it. It runs only on your computer.

## How the evaluation works

- A rating of 4 or more counts as a like.
- Each user's latest 20% of ratings are the test set. Models learn from the rest.
- Ratings tied at the cutoff time are all held out, since their real order is unknown.
- Intervals come from resampling test users 10,000 times. Models are compared user by user.
- Settings were tuned on a validation split cut from the training data, not on the test set.
- Movies already rated in training are never recommended.

## Limitations

- The intervals cover which users were tested, not randomness in training or the choice of split.
- The split is per user, not at one global date, so models can learn from other users' later activity.
- Offline scores only credit movies the user happened to rate, so good unseen suggestions count as misses.
- The content model has no plot descriptions, only genres, decade and sparse tags.

## Code

- `src/reco/data.py`: download, time split, matrices
- `src/reco/models.py`: the five models, sharing `fit` and `score`
- `src/reco/evaluate.py`: metrics, comparison, tuning
- `src/reco/cli.py`: commands
- `src/reco/web.py`, `src/reco/index.html`: web demo

"""Offline evaluation: hide each user's latest ratings and try to predict them."""

import itertools
from functools import partial

import numpy as np
import pandas as pd

from .data import Dataset, liked, movie_text, split_by_time, to_matrix
from .models import ALS, ContentBased, Hybrid, ItemKNN, Popularity, top_n


def ranking_metrics(ranked, relevant, k):
    """Recall@k and NDCG@k for each user with at least one relevant movie.

    Recall is divided by min(k, number relevant), so 1.0 is always reachable.
    """
    discounts = 1 / np.log2(np.arange(2, k + 2))
    recalls, ndcgs = [], []
    for row, truth in zip(ranked, relevant):
        if not truth:
            continue
        hits = np.array([item in truth for item in row[:k]], dtype=float)
        possible = min(k, len(truth))
        recalls.append(hits.sum() / possible)
        ndcgs.append((hits * discounts[: len(hits)]).sum() / discounts[:possible].sum())
    return np.array(recalls), np.array(ndcgs)


def bootstrap_interval(values, samples=10_000, seed=0):
    """95% interval for the mean, from resampling users with replacement.

    Covers the luck of which users were tested, not of how the model was trained.
    """
    picks = np.random.default_rng(seed).integers(0, len(values), (samples, len(values)))
    low, high = np.percentile(values[picks].mean(axis=1), [2.5, 97.5])
    return float(low), float(high)


class Experiment:
    """One train/test split, reused so every model faces the same test."""

    def __init__(self, data: Dataset, train: pd.DataFrame, test: pd.DataFrame):
        shape = (data.n_users, data.n_items)
        self.n_items = data.n_items
        self.likes = to_matrix(liked(train), shape)
        self.seen = to_matrix(train, shape)  # never recommend what was already rated
        truth = liked(test).groupby("user")["item"].agg(set)
        self.relevant = [truth.get(u, set()) for u in range(data.n_users)]

    def per_user(self, model, k=10):
        """Recall and NDCG per test user (same order for every model), and coverage."""
        ranked = top_n(model.fit(self.likes).score(self.likes), self.seen, k)
        recalls, ndcgs = ranking_metrics(ranked, self.relevant, k)
        return recalls, ndcgs, len(np.unique(ranked)) / self.n_items

    def run(self, model, k=10):
        recalls, ndcgs, coverage = self.per_user(model, k)
        return {
            f"Recall@{k}": recalls.mean(),
            f"NDCG@{k}": ndcgs.mean(),
            "Coverage": coverage,
            "Users": len(recalls),
        }


def compare(data: Dataset, k=10) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Scores with 95% intervals, and how far ALS is ahead of each other model.

    Gaps are measured user by user. That is far more sensitive than checking
    whether two models' own intervals overlap.
    """
    train, test = split_by_time(data.ratings)
    experiment = Experiment(data, train, test)
    texts = movie_text(data, held_out=test)
    models = {
        "Popularity": Popularity(),
        "Content-based": ContentBased(texts),
        "Item-item CF": ItemKNN(),
        "ALS": ALS(),
        "Hybrid": Hybrid(texts),
    }
    results = {name: experiment.per_user(model, k) for name, model in models.items()}
    scores, gaps = {}, {}
    for name, (recalls, ndcgs, coverage) in results.items():
        scores[name], gap = {}, {}
        for metric, values, best in (
            (f"Recall@{k}", recalls, results["ALS"][0]),
            (f"NDCG@{k}", ndcgs, results["ALS"][1]),
        ):
            for row, sample in ((scores[name], values), (gap, best - values)):
                row[metric] = sample.mean()
                row[f"{metric} low"], row[f"{metric} high"] = bootstrap_interval(sample)
        scores[name] |= {"Coverage": coverage, "Users": len(recalls)}
        if name != "ALS":
            gaps[f"ALS - {name}"] = gap
    return pd.DataFrame(scores).T, pd.DataFrame(gaps).T


GRIDS = {
    "itemknn": (ItemKNN, {"neighbours": [50, 100, 200], "shrink": [0.0, 10.0, 50.0]}),
    "als": (ALS, {"factors": [32, 64], "reg": [10.0, 50.0, 100.0], "alpha": [2.0, 10.0, 20.0]}),
    "hybrid": (Hybrid, {"weight": [0.0, 0.1, 0.2, 0.3, 0.5]}),
}


def tune(data: Dataset, name: str, k=10) -> pd.DataFrame:
    """Try settings on a validation split cut from train. Test data stays unused."""
    train, test = split_by_time(data.ratings)
    fitting, validation = split_by_time(train)
    experiment = Experiment(data, fitting, validation)
    cls, grid = GRIDS[name]
    if cls is Hybrid:
        cls = partial(Hybrid, movie_text(data, held_out=pd.concat([validation, test])))
    rows = []
    for values in itertools.product(*grid.values()):
        params = dict(zip(grid, values))
        rows.append(params | experiment.run(cls(**params), k))
    return pd.DataFrame(rows).sort_values(f"NDCG@{k}", ascending=False)

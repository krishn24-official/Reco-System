"""Offline evaluation: hide each user's latest ratings and try to predict them."""

import itertools

import numpy as np
import pandas as pd

from .data import Dataset, liked, movie_text, split_by_time, to_matrix
from .models import ALS, ContentBased, ItemKNN, Popularity, top_n


def ranking_metrics(ranked, relevant, k):
    """Mean recall@k and NDCG@k over users with at least one relevant movie.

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
    return float(np.mean(recalls)), float(np.mean(ndcgs)), len(recalls)


class Experiment:
    """One train/test split, reused so every model faces the same test."""

    def __init__(self, data: Dataset, train: pd.DataFrame, test: pd.DataFrame):
        shape = (data.n_users, data.n_items)
        self.n_items = data.n_items
        self.likes = to_matrix(liked(train), shape)
        self.seen = to_matrix(train, shape)  # never recommend what was already rated
        truth = liked(test).groupby("user")["item"].agg(set)
        self.relevant = [truth.get(u, set()) for u in range(data.n_users)]

    def run(self, model, k=10):
        ranked = top_n(model.fit(self.likes).score(self.likes), self.seen, k)
        recall, ndcg, users = ranking_metrics(ranked, self.relevant, k)
        coverage = len(np.unique(ranked)) / self.n_items
        return {f"Recall@{k}": recall, f"NDCG@{k}": ndcg, "Coverage": coverage, "Users": users}


def compare(data: Dataset, k=10) -> pd.DataFrame:
    train, test = split_by_time(data.ratings)
    experiment = Experiment(data, train, test)
    models = {
        "Popularity": Popularity(),
        "Content-based": ContentBased(movie_text(data, held_out=test)),
        "Item-item CF": ItemKNN(),
        "ALS": ALS(),
    }
    return pd.DataFrame({name: experiment.run(m, k) for name, m in models.items()}).T


GRIDS = {
    "itemknn": (ItemKNN, {"neighbours": [50, 100, 200], "shrink": [0.0, 10.0, 50.0]}),
    "als": (ALS, {"factors": [32, 64], "reg": [10.0, 50.0, 100.0], "alpha": [2.0, 10.0, 20.0]}),
}


def tune(data: Dataset, name: str, k=10) -> pd.DataFrame:
    """Try settings on a validation split cut from train. Test data stays unused."""
    train, _ = split_by_time(data.ratings)
    experiment = Experiment(data, *split_by_time(train))
    cls, grid = GRIDS[name]
    rows = []
    for values in itertools.product(*grid.values()):
        params = dict(zip(grid, values))
        rows.append(params | experiment.run(cls(**params), k))
    return pd.DataFrame(rows).sort_values(f"NDCG@{k}", ascending=False)

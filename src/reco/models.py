"""Recommenders sharing one interface.

fit(likes)      learn from a users x movies matrix of likes
score(history)  score every movie for each row of likes in `history`

score() takes a history rather than a user id, so a brand-new visitor can be
scored from a few clicks without retraining.
"""

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize


class Popularity:
    """Everyone gets the most-liked movies. The baseline to beat."""

    def fit(self, likes):
        self.counts = np.asarray(likes.sum(axis=0)).ravel()
        return self

    def score(self, history):
        return np.tile(self.counts, (history.shape[0], 1))


class ContentBased:
    """Recommend movies whose genres, decade and tags resemble the liked ones."""

    def __init__(self, texts):
        self.texts = texts

    def fit(self, likes):
        # TF-IDF rows are unit length, so a dot product is cosine similarity.
        self.vectors = TfidfVectorizer(sublinear_tf=True).fit_transform(self.texts)
        return self

    def score(self, history):
        profile = normalize(history @ self.vectors)
        return (profile @ self.vectors.T).toarray()

    def similar(self, item):
        return (self.vectors[item] @ self.vectors.T).toarray().ravel()


class ItemKNN:
    """'People who liked this also liked': item-to-item collaborative filtering."""

    def __init__(self, neighbours=100, shrink=10.0):
        self.neighbours = neighbours
        self.shrink = shrink

    def fit(self, likes):
        # Most movie pairs share no fans, so staying sparse saves gigabytes.
        together = (likes.T @ likes).tocoo()
        norm = np.sqrt(np.asarray(likes.sum(axis=0)).ravel())
        # Shrinkage distrusts similarities based on only a few shared fans.
        values = together.data / (norm[together.row] * norm[together.col] + self.shrink)
        other = together.row != together.col
        row, col, values = together.row[other], together.col[other], values[other]
        self.similarity = sparse.csr_matrix((values, (row, col)), shape=together.shape)

        # Sort by movie, then by falling similarity, and keep each movie's first k.
        order = np.lexsort((-values, row))
        row, col, values = row[order], col[order], values[order]
        rank = np.arange(len(row)) - np.searchsorted(row, row)
        keep = rank < self.neighbours
        self.top = sparse.csr_matrix((values[keep], (row[keep], col[keep])), shape=together.shape)
        return self

    def score(self, history):
        return (history @ self.top.T).toarray()

    def similar(self, item):
        return self.similarity[item].toarray().ravel()


class ALS:
    """Matrix factorization for implicit feedback (Hu, Koren & Volinsky, 2008).

    Learns a short taste vector per user and per movie. Alternating least
    squares fixes one side, solves the other exactly, and repeats.
    """

    def __init__(self, factors=64, reg=50.0, alpha=10.0, iterations=15, seed=0):
        self.factors = factors
        self.reg = reg
        self.alpha = alpha
        self.iterations = iterations
        self.seed = seed

    def fit(self, likes):
        likes = likes.tocsr()
        by_item = likes.T.tocsr()
        rng = np.random.default_rng(self.seed)
        self.items = rng.normal(0, 0.1, (likes.shape[1], self.factors))
        for _ in range(self.iterations):
            users = self._solve(likes, self.items)
            self.items = self._solve(by_item, users)
        return self

    def _solve(self, matrix, fixed):
        """Best vector for each row of `matrix`, given the other side's vectors."""
        base = fixed.T @ fixed + self.reg * np.eye(self.factors)
        result = np.zeros((matrix.shape[0], self.factors))
        for row in range(matrix.shape[0]):
            index = matrix.indices[matrix.indptr[row] : matrix.indptr[row + 1]]
            if len(index):
                seen = fixed[index]
                left = base + self.alpha * seen.T @ seen
                result[row] = np.linalg.solve(left, (1 + self.alpha) * seen.sum(axis=0))
        return result

    def score(self, history):
        return self._solve(history.tocsr(), self.items) @ self.items.T

    def similar(self, item):
        unit = normalize(self.items)
        return unit @ unit[item]


class Hybrid:
    """ALS blended with the content model, so movies nobody liked still count.

    `weight` is the content share: 0 is pure ALS, 1 is pure content.
    """

    def __init__(self, texts, weight=0.2):
        self.als = ALS()
        self.content = ContentBased(texts)
        self.weight = weight

    def fit(self, likes):
        self.als.fit(likes)
        self.content.fit(likes)
        return self

    def score(self, history):
        return self._blend(self.als.score(history), self.content.score(history))

    def similar(self, item):
        return self._blend(self.als.similar(item)[None, :], self.content.similar(item)[None, :])[0]

    def _blend(self, als, content):
        return (1 - self.weight) * self._scale(als) + self.weight * self._scale(content)

    @staticmethod
    def _scale(scores):
        """Give each row a spread of 1, so that neither model dominates by its units."""
        spread = scores.std(axis=1, keepdims=True)
        return scores / np.where(spread > 0, spread, 1)


def top_n(scores, exclude, n):
    """Indices of the n best movies per row, skipping those in `exclude`."""
    scores = scores.astype(np.float64, copy=True)
    scores[exclude.nonzero()] = -np.inf
    return np.argsort(-scores, axis=1, kind="stable")[:, :n]

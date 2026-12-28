import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from reco.data import split_by_time
from reco.evaluate import ranking_metrics
from reco.models import ALS, ContentBased, ItemKNN, top_n

# Users 0-4 like movies 0-2; users 5-9 like movies 3-5.
LIKES = sparse.csr_matrix(np.kron(np.eye(2), np.ones((5, 3))).astype(np.float32))


def test_split_holds_out_each_users_latest_ratings():
    ratings = pd.DataFrame(
        {"user": [0] * 5 + [1] * 5, "item": list(range(5)) * 2, "timestamp": [5, 4, 3, 2, 1, 1, 2, 3, 4, 5]}
    )
    train, test = split_by_time(ratings)
    assert len(train) == 8
    assert dict(zip(test["user"], test["item"])) == {0: 0, 1: 4}


def test_metrics_match_hand_calculation():
    recall, ndcg, users = ranking_metrics([[7, 1, 8], [1, 2, 3]], [{1, 2}, set()], k=3)
    assert users == 1  # the user with nothing to predict is skipped
    assert recall == pytest.approx(0.5)
    assert ndcg == pytest.approx((1 / np.log2(3)) / (1 + 1 / np.log2(3)))


def test_top_n_skips_seen_movies():
    ranked = top_n(np.array([[3.0, 2.0, 1.0]]), sparse.csr_matrix([[1, 0, 0]]), 2)
    assert ranked.tolist() == [[1, 2]]


@pytest.mark.parametrize("model", [ItemKNN(neighbours=2, shrink=0), ALS(factors=2, reg=0.1)])
def test_collaborative_models_serve_a_new_user_from_their_taste_group(model):
    visitor = sparse.csr_matrix(np.array([[1, 0, 0, 0, 0, 0]], dtype=np.float32))
    ranked = top_n(model.fit(LIKES).score(visitor), visitor, 2)
    assert set(ranked[0]) == {1, 2}


def test_content_model_prefers_matching_genre():
    model = ContentBased(["scifi space", "romance", "scifi robots"]).fit(None)
    history = sparse.csr_matrix([[1.0, 0.0, 0.0]])
    assert top_n(model.score(history), history, 1)[0, 0] == 2


def test_itemknn_handles_movies_nobody_liked():
    likes = sparse.csr_matrix(np.array([[1, 1, 0], [1, 1, 0]], dtype=np.float32))
    model = ItemKNN(neighbours=2, shrink=0).fit(likes)
    assert np.isfinite(model.similarity.data).all()
    assert model.similar(0).argmax() == 1

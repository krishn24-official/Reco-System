import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from reco.data import Dataset, movie_text, split_by_time
from reco.evaluate import bootstrap_interval, ranking_metrics
from reco.models import ALS, ContentBased, Hybrid, ItemKNN, top_n

# Users 0-4 like movies 0-2; users 5-9 like movies 3-5.
LIKES = sparse.csr_matrix(np.kron(np.eye(2), np.ones((5, 3))).astype(np.float32))


def test_split_holds_out_each_users_latest_ratings():
    ratings = pd.DataFrame(
        {"user": [0] * 5 + [1] * 5, "item": list(range(5)) * 2, "timestamp": [5, 4, 3, 2, 1, 1, 2, 3, 4, 5]}
    )
    train, test = split_by_time(ratings)
    assert len(train) == 8
    assert dict(zip(test["user"], test["item"])) == {0: 0, 1: 4}


def test_split_never_separates_ratings_with_the_same_timestamp():
    # The 80% cutoff falls between user 0's two ratings at time 4.
    ratings = pd.DataFrame(
        {"user": [0] * 5 + [1], "item": [0, 1, 2, 3, 4, 0], "timestamp": [1, 2, 3, 4, 4, 9]}
    )
    train, test = split_by_time(ratings)
    assert test["item"].tolist() == [3, 4]
    assert len(train) == 4  # user 1's only rating stays in train


def test_movie_text_drops_only_the_tags_users_wrote_on_their_held_out_movies():
    data = Dataset(
        movies=pd.DataFrame({"title": ["A (1999)", "B (2001)"], "genres": ["Sci-Fi|Drama", "Comedy"]}),
        ratings=pd.DataFrame(),
        tags=pd.DataFrame({"user": [0, 1, 0], "item": [0, 0, 1], "tag": ["leak", "public", "kept"]}),
        n_users=2,
    )
    held_out = pd.DataFrame({"user": [0], "item": [0]})
    first, second = (set(text.split()) for text in movie_text(data, held_out))
    assert first == {"SciFi", "Drama", "decade1990s", "public"}
    assert second == {"Comedy", "decade2000s", "kept"}
    assert "leak" in movie_text(data)[0]


def test_bootstrap_interval_matches_the_normal_approximation():
    values = np.array([0.0, 1.0] * 200)  # mean 0.5, standard error 0.025
    assert bootstrap_interval(values) == pytest.approx((0.451, 0.549), abs=0.006)


def test_metrics_match_hand_calculation():
    recall, ndcg = ranking_metrics([[7, 1, 8], [1, 2, 3]], [{1, 2}, set()], k=3)
    assert len(recall) == 1  # the user with nothing to predict is skipped
    assert recall[0] == pytest.approx(0.5)
    assert ndcg[0] == pytest.approx((1 / np.log2(3)) / (1 + 1 / np.log2(3)))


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


def test_hybrid_uses_content_only_as_far_as_its_weight():
    texts = ["war", "war", "romance", "war", "romance", "romance"]
    visitor = sparse.csr_matrix(np.array([[1, 0, 0, 0, 0, 0]], dtype=np.float32))
    pure_als = Hybrid(texts, weight=0).fit(LIKES).score(visitor)[0]
    pure_content = Hybrid(texts, weight=1).fit(LIKES).score(visitor)[0]
    blend = Hybrid(texts, weight=0.5).fit(LIKES).score(visitor)[0]
    als = ALS().fit(LIKES).score(visitor)[0]
    assert pure_als == pytest.approx(als / als.std())
    assert pure_content[1] == pure_content[3] > pure_content[2] == 0
    assert blend == pytest.approx((pure_als + pure_content) / 2)


def test_itemknn_handles_movies_nobody_liked():
    likes = sparse.csr_matrix(np.array([[1, 1, 0], [1, 1, 0]], dtype=np.float32))
    model = ItemKNN(neighbours=2, shrink=0).fit(likes)
    assert np.isfinite(model.similarity.data).all()
    assert model.similar(0).argmax() == 1

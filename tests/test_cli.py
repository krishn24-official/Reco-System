import sys

import pandas as pd
import pytest

from reco.cli import find, main, suggest
from reco.data import Dataset


@pytest.fixture
def data():
    movies = pd.DataFrame(
        [
            ("Matrix, The (1999)", "Action|Sci-Fi"),
            ("Matrix Reloaded, The (2003)", "Action|Sci-Fi"),
            ("Quiet Love (1980)", "Romance"),
            ("Forgotten Love (1980)", "Romance"),  # rated, but liked by nobody
            ("City of Lost Children, The (Cité des enfants perdus, La) (1995)", "Fantasy"),
        ],
        columns=["title", "genres"],
    )
    ratings = pd.DataFrame(
        [(0, 0, 5.0), (0, 1, 4.0), (1, 0, 5.0), (1, 1, 4.0), (2, 0, 4.0), (2, 2, 2.0), (2, 3, 2.0)],
        columns=["user", "item", "rating"],
    )
    tags = pd.DataFrame({"user": [0], "item": [0], "tag": ["hackers"]})
    return Dataset(movies=movies, ratings=ratings, tags=tags, n_users=3)


@pytest.mark.parametrize(
    "query, item",
    [
        ("The Matrix", 0),
        ("the matrix (1999)", 0),
        ("Matrix, The", 0),
        ("The Matrix Reloaded", 1),
        ("The City of Lost Children", 4),
    ],
)
def test_find_accepts_natural_and_stored_titles(data, query, item):
    assert find(data, query) == item


def test_find_exits_when_nothing_matches(data):
    with pytest.raises(SystemExit, match="No movie title contains"):
        find(data, "Inception")


@pytest.mark.parametrize("similar", [True, False])
@pytest.mark.parametrize("name", ["itemknn", "als"])
def test_movie_nobody_liked_falls_back_to_content(data, name, similar):
    ranked, used = suggest(data, name, [3], 1, similar)
    assert used == "content"
    assert ranked.tolist() == [2]


@pytest.mark.parametrize("name", ["itemknn", "als"])
def test_liked_movie_keeps_the_requested_model(data, name):
    ranked, used = suggest(data, name, [0], 1)
    assert used == name
    assert ranked.tolist() == [1]


@pytest.mark.parametrize("similar", [True, False])
def test_hybrid_handles_a_movie_nobody_liked_without_falling_back(data, similar):
    ranked, used = suggest(data, "hybrid", [3], 5, similar)
    assert used == "hybrid"
    assert ranked.tolist() == [2]  # and nothing unrelated pads the list


def test_movies_without_evidence_are_not_listed(data):
    ranked, _ = suggest(data, "itemknn", [0], 5)
    assert ranked.tolist() == [1]


@pytest.mark.parametrize("n", ["0", "-1"])
def test_n_must_be_positive(monkeypatch, capsys, n):
    monkeypatch.setattr(sys, "argv", ["reco", "similar", "Toy Story", "-n", n])
    with pytest.raises(SystemExit):
        main()
    assert "must be at least 1" in capsys.readouterr().err

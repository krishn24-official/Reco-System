import sys

import pandas as pd
import pytest

from reco.cli import find, main, search, suggest
from reco.data import Dataset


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


@pytest.mark.parametrize(
    "query, items",
    [
        ("It", [2, 1, 0]),  # exact titles first, each group most-rated first
        ("it (1990)", [1]),
        ("The Visit", [3]),
        ("Visit", [3]),
        ("isi", [3]),
    ],
)
def test_exact_titles_come_before_more_popular_partial_matches(query, items):
    titles = ["Fugitive, The (1993)", "It (1990)", "It (2017)", "Visit, The (Besuch, Der) (1964)"]
    rated = [0] * 5 + [1] + [2] * 2
    data = Dataset(
        movies=pd.DataFrame({"title": titles}),
        ratings=pd.DataFrame({"item": rated}),
        tags=pd.DataFrame(),
        n_users=5,
    )
    found = search(data, query).tolist()
    assert found[: len(items)] == items


def test_spaces_around_a_title_are_ignored(data):
    assert find(data, "  The Matrix ") == 0


@pytest.mark.parametrize("query", ["", "   "])
def test_blank_title_matches_nothing(data, query):
    assert search(data, query).empty
    with pytest.raises(SystemExit, match="No movie title contains"):
        find(data, query)


@pytest.mark.parametrize("port", ["-1", "65536"])
def test_port_must_be_in_range(monkeypatch, capsys, port):
    monkeypatch.setattr(sys, "argv", ["reco", "serve", f"--port={port}"])
    with pytest.raises(SystemExit):
        main()
    assert "must be between 0 and 65535" in capsys.readouterr().err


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

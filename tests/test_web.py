import json
import threading
from urllib.error import HTTPError
from urllib.request import urlopen

import pytest

from reco.cli import MODELS
from reco.web import Server, serve, train


@pytest.fixture
def get(data):
    with Server(0, data) as server:
        server.models = train(data)
        threading.Thread(target=server.serve_forever, daemon=True).start()

        def fetch(path):
            with urlopen(f"http://127.0.0.1:{server.server_port}{path}", timeout=10) as response:
                return response.read().decode()

        yield fetch
        server.shutdown()


def test_page_offers_every_model(get):
    page = get("/")
    assert all(f"  {name}: [" in page for name in MODELS)


def test_search_puts_the_most_rated_match_first(get):
    found = json.loads(get("/api/search?q=the%20matrix"))
    assert [movie["id"] for movie in found] == [0, 1]
    assert json.loads(get("/api/search?q=")) == []


def test_recommend_answers_for_every_model_and_reports_fallback(get):
    body = json.loads(get("/api/recommend?items=3"))
    assert [movie["id"] for movie in body["picks"]] == [3]
    assert set(body["results"]) == set(MODELS)
    assert body["results"]["als"]["used"] == "content"
    assert [movie["id"] for movie in body["results"]["als"]["movies"]] == [2]


@pytest.mark.parametrize("items", ["", "x", "-1", "5", ",".join(map(str, range(21)))])
def test_bad_items_are_rejected(get, items):
    with pytest.raises(HTTPError) as error:
        get(f"/api/recommend?items={items}")
    assert error.value.code == 400


def test_a_port_already_in_use_is_reported(data):
    with Server(0, data) as server:
        with pytest.raises(SystemExit, match="Try another with --port"):
            serve(data, server.server_port)

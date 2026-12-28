"""Download MovieLens, split it by time, and build user x movie matrices."""

import io
import ssl
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import certifi
import numpy as np
import pandas as pd
from scipy import sparse

URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
DATA_DIR = Path(__file__).resolve().parents[2] / "data"
LIKE_THRESHOLD = 4.0  # a rating of 4+ counts as "liked"


@dataclass
class Dataset:
    movies: pd.DataFrame  # row number == item index
    ratings: pd.DataFrame  # columns: user, item, rating, timestamp
    tags: pd.DataFrame  # columns: user, item, tag
    n_users: int

    @property
    def n_items(self) -> int:
        return len(self.movies)


def download() -> None:
    names = ("movies.csv", "ratings.csv", "tags.csv")
    if all((DATA_DIR / n).exists() for n in names):
        return
    print(f"Downloading {URL}")
    # Some Windows installs lack this site's root certificate, so use certifi's list.
    context = ssl.create_default_context(cafile=certifi.where())
    with urllib.request.urlopen(URL, timeout=60, context=context) as response:
        archive = zipfile.ZipFile(io.BytesIO(response.read()))
    DATA_DIR.mkdir(exist_ok=True)
    for name in names:
        (DATA_DIR / name).write_bytes(archive.read(f"ml-latest-small/{name}"))


def load() -> Dataset:
    download()
    movies = pd.read_csv(DATA_DIR / "movies.csv")
    ratings = pd.read_csv(DATA_DIR / "ratings.csv")
    tags = pd.read_csv(DATA_DIR / "tags.csv")

    # Models need indices 0..n-1, not the original ids.
    item_index = pd.Series(movies.index, index=movies["movieId"])
    user_ids = np.sort(ratings["userId"].unique())
    user_index = pd.Series(np.arange(len(user_ids)), index=user_ids)
    for frame in (ratings, tags):
        frame["user"] = frame["userId"].map(user_index)
        frame["item"] = frame["movieId"].map(item_index)
    return Dataset(
        movies=movies,
        ratings=ratings[["user", "item", "rating", "timestamp"]],
        tags=tags[["user", "item", "tag"]].dropna(),
        n_users=len(user_ids),
    )


def split_by_time(ratings: pd.DataFrame, test_fraction: float = 0.2):
    """Hold out each user's most recent ratings, so we predict later from earlier.

    Ratings sharing a timestamp have no known order, so a tie at the cutoff is
    held out whole. Some users therefore have more than `test_fraction` held out.
    """
    ordered = ratings.sort_values(["user", "timestamp", "item"])
    position = ordered.groupby("user").cumcount()
    size = ordered.groupby("user")["item"].transform("size")
    held_out = position >= np.ceil(size * (1 - test_fraction))
    cutoff = ordered["timestamp"].where(held_out).groupby(ordered["user"]).transform("min")
    is_test = ordered["timestamp"] >= cutoff  # false when nothing is held out (NaN)
    return ordered[~is_test], ordered[is_test]


def to_matrix(ratings: pd.DataFrame, shape: tuple[int, int]) -> sparse.csr_matrix:
    """Binary matrix: 1 where the user has a row for that movie."""
    values = np.ones(len(ratings), dtype=np.float32)
    return sparse.csr_matrix((values, (ratings["user"], ratings["item"])), shape=shape)


def liked(ratings: pd.DataFrame) -> pd.DataFrame:
    return ratings[ratings["rating"] >= LIKE_THRESHOLD]


def movie_text(data: Dataset, held_out: pd.DataFrame | None = None) -> list[str]:
    """One text per movie: genres, decade and user tags.

    Tags a user wrote on a movie held out for them are dropped, because they
    would reveal that the user went on to watch it.
    """
    tags = data.tags
    if held_out is not None:
        pairs = pd.MultiIndex.from_frame(held_out[["user", "item"]])
        tags = tags[~pd.MultiIndex.from_frame(tags[["user", "item"]]).isin(pairs)]
    joined = tags.groupby("item")["tag"].agg(" ".join)
    year = data.movies["title"].str.extract(r"\((\d{4})\)\s*$")[0]
    decade = ("decade" + year.str[:3] + "0s").fillna("")
    genres = (
        data.movies["genres"]
        .str.replace("(no genres listed)", "", regex=False)
        .str.replace("-", "", regex=False)
        .str.replace("|", " ", regex=False)
    )
    text = genres + " " + decade + " " + joined.reindex(data.movies.index).fillna("")
    return text.tolist()

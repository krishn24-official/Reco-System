import pandas as pd
import pytest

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

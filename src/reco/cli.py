import argparse
import sys

import numpy as np
from scipy import sparse

from .data import liked, load, movie_text, to_matrix
from .evaluate import GRIDS, compare, tune
from .models import ALS, ContentBased, Hybrid, ItemKNN, Popularity, top_n

MODELS = ("popularity", "content", "itemknn", "als", "hybrid")


def build(name, data):
    """Train on all ratings, for actual use rather than evaluation."""
    likes = to_matrix(liked(data.ratings), (data.n_users, data.n_items))
    model = {
        "popularity": Popularity,
        "content": lambda: ContentBased(movie_text(data)),
        "itemknn": ItemKNN,
        "als": ALS,
        "hybrid": lambda: Hybrid(movie_text(data)),
    }[name]()
    return model.fit(likes)


def positive_int(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def port_number(text):
    value = int(text)
    if not 0 <= value <= 65535:
        raise argparse.ArgumentTypeError("must be between 0 and 65535")
    return value


def search(data, query):
    """Movies whose title contains the query: exact titles first, then most-rated.

    An exact title may leave out the year and anything else in brackets, so "It"
    finds "It (2017)" before the many popular titles containing those letters.
    MovieLens writes "Matrix, The (1999)", so "The Matrix (1999)" is searched too.
    """
    query = query.strip()
    if not query:
        return data.movies.index[:0]
    titles = data.movies["title"]
    natural = titles.str.replace(r"^(.*?), (The|An|A)(?= \(|$)", r"\2 \1", regex=True)
    found = [t.str.contains(query, case=False, regex=False) for t in (titles, natural)]
    matches = data.movies.index[found[0] | found[1]]
    counts = data.ratings["item"].value_counts().reindex(matches, fill_value=0)
    ranked = counts.sort_values(ascending=False, kind="stable").index
    exact = np.zeros(len(titles), dtype=bool)
    for t in (titles, natural):
        for form in (t, t.str.replace(r" \(.*$", "", regex=True)):
            exact |= (form.str.lower() == query.lower()).to_numpy()
    first = exact[ranked]
    return ranked[first].append(ranked[~first])


def find(data, query):
    matches = search(data, query)
    if matches.empty:
        sys.exit(f"No movie title contains {query!r}")
    return matches[0]


def suggest(data, name, items, n, similar=False, trained=None):
    """Best n movies for the given ones, and the name of the model that chose them.

    Collaborative models know nothing about movies nobody liked and score
    everything zero, so the content model answers instead. Pass `trained`, a dict
    of fitted models by name, to skip training.
    """
    history = sparse.csr_matrix(
        (np.ones(len(items), dtype=np.float32), ([0] * len(items), items)),
        shape=(1, data.n_items),
    )
    for name in dict.fromkeys((name, "content")):
        model = trained[name] if trained else build(name, data)
        scores = model.similar(items[0])[None, :] if similar else model.score(history)
        if scores.any():
            break
    ranked = top_n(scores, history, n)[0]
    # A zero score means "no evidence", not a weak match. The given movies
    # themselves reappear at the end when n exceeds what is left to suggest.
    keep = (scores[0, ranked] != 0) & ~np.isin(ranked, items)
    return ranked[keep], name


def show(data, items):
    for rank, item in enumerate(items, 1):
        movie = data.movies.loc[item]
        print(f"{rank:>3}. {movie['title']}  [{movie['genres']}]")


def main():
    parser = argparse.ArgumentParser(prog="reco")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("evaluate", help="compare all models on held-out ratings")
    tuning = commands.add_parser("tune", help="search settings on a validation split")
    tuning.add_argument("model", choices=GRIDS)
    similar = commands.add_parser("similar", help="movies like this one")
    similar.add_argument("title")
    similar.add_argument("--model", choices=MODELS[1:], default="itemknn")
    recommend = commands.add_parser("recommend", help="recommend from movies you like")
    recommend.add_argument("titles", nargs="+")
    recommend.add_argument("--model", choices=MODELS, default="als")
    serving = commands.add_parser("serve", help="open the web demo on this computer")
    serving.add_argument("--port", type=port_number, default=8000)
    for sub in (similar, recommend):
        sub.add_argument("-n", type=positive_int, default=10)
    args = parser.parse_args()

    # Titles contain accents that a Windows console code page may not support.
    sys.stdout.reconfigure(encoding="utf-8")
    data = load()
    if args.command == "evaluate":
        scores, gaps = compare(data)
        print(scores.astype({"Users": int}).to_string(float_format="{:.4f}".format))
        print("\nLead of ALS, user by user (low/high: 95% interval; a real gap excludes 0)")
        print(gaps.to_string(float_format="{:+.4f}".format))
    elif args.command == "tune":
        print(tune(data, args.model).to_string(index=False, float_format="{:.4f}".format))
    elif args.command == "serve":
        from .web import serve  # web imports this module

        serve(data, args.port)
    else:
        titles = [args.title] if args.command == "similar" else args.titles
        items = sorted({find(data, t) for t in titles})
        print("Based on: " + ", ".join(data.movies.loc[items, "title"]))
        ranked, used = suggest(data, args.model, items, args.n, args.command == "similar")
        if used != args.model:
            print(f"Too few likes for the {args.model} model, using {used} instead")
        show(data, ranked)

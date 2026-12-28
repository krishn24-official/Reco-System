"""A local web page for trying the models. Standard library server, no framework."""

import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from .cli import MODELS, build, search, suggest

PAGE = Path(__file__).with_name("index.html")
MAX_PICKS = 20


class BadRequest(Exception):
    pass


def train(data):
    hybrid = build("hybrid", data)
    # The hybrid already contains trained ALS and content models.
    ready = {"hybrid": hybrid, "als": hybrid.als, "content": hybrid.content}
    return {name: ready.get(name) or build(name, data) for name in MODELS}


def describe(data, items):
    rows = data.movies.loc[list(items)]
    return [
        {"id": int(item), "title": title, "genres": [] if genres.startswith("(") else genres.split("|")}
        for item, title, genres in zip(rows.index, rows["title"], rows["genres"])
    ]


def parse_items(text, n_items):
    try:
        items = sorted({int(part) for part in text.split(",")})
    except ValueError:
        raise BadRequest("items must be movie numbers separated by commas") from None
    if len(items) > MAX_PICKS:
        raise BadRequest(f"at most {MAX_PICKS} movies")
    if items[0] < 0 or items[-1] >= n_items:
        raise BadRequest("unknown movie")
    return items


def recommend(data, models, items, n=10):
    """Every model's list, so the page can switch and compare without asking again."""
    results = {}
    for name in MODELS:
        ranked, used = suggest(data, name, items, n, trained=models)
        results[name] = {"used": used, "movies": describe(data, ranked)}
    return {"picks": describe(data, items), "results": results}


class Server(ThreadingHTTPServer):
    daemon_threads = True
    # On Windows, address reuse would let two servers share a port silently.
    allow_reuse_address = os.name != "nt"

    def __init__(self, port, data):
        super().__init__(("127.0.0.1", port), Handler)
        self.data = data
        self.models = None  # set once trained


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        url = urlsplit(self.path)
        query = {key: values[0] for key, values in parse_qs(url.query).items()}
        data = self.server.data
        try:
            if url.path == "/":
                self.reply(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            elif url.path == "/api/search":
                text = query.get("q", "").strip()
                self.reply_json(200, describe(data, search(data, text)[:8]) if text else [])
            elif url.path == "/api/recommend":
                items = parse_items(query.get("items", ""), data.n_items)
                self.reply_json(200, recommend(data, self.server.models, items))
            else:
                self.reply_json(404, {"error": "not found"})
        except BadRequest as error:
            self.reply_json(400, {"error": str(error)})

    def reply_json(self, status, value):
        self.reply(status, json.dumps(value).encode(), "application/json")

    def reply(self, status, body, content_type):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


def serve(data, port):
    # Claim the port first, so a clash fails before the slow training.
    try:
        server = Server(port, data)
    except OSError as error:
        raise SystemExit(f"Cannot use port {port} ({error.strerror}). Try another with --port.")
    with server:
        print("Training the models. This can take a minute...", flush=True)
        server.models = train(data)
        print(f"Open http://localhost:{server.server_port}  (Ctrl+C to stop)", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass

"""One Keep / skip queue over every library: pixiv + osu!, Danbooru and Twitter together.

    python -m manneko.rater --library hq      C:/Users/ceejc/manneko/data_hq      C:/Users/ceejc/manneko/labels_hq \
                            --library danbooru C:/Users/ceejc/manneko-hq/data     C:/Users/ceejc/manneko/labels \
                            --library twitter  C:/Users/ceejc/manneko/data_twitter C:/Users/ceejc/manneko/labels_twitter  # port 8011

The quality model is one model over every library (hq quality --also), so the ratings need
not be made apart. Each face asked about is one the model is least sure of: scored nearest
KEEP_EDGE, the site's cutoff, taking turns between the sources (Danbooru, pixiv, osu!,
Twitter), with a face from anywhere every EXPLORE-th turn so the model sees the whole range.
Keep is saved as Good and Skip as Poor in the face's own library (its labels/quality.jsonl,
the same records the browser's Keep / skip writes). Every RETRAIN_EVERY ratings the model is
retrained over every library in the background, and the next faces come from the new scores.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import io
import json
import random
import re
import sys
import threading
import time
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote

from manneko import app

KEEP_EDGE = 0.7       # the site's cutoff; web/browse.js uses the same edge
KEEP_BAND = 0.15      # faces scored within this of KEEP_EDGE are the edge cases
MIN_POOL = 300        # a narrow band is topped up with the next-nearest faces
EXPLORE = 5           # every 5th face is any face
RETRAIN_EVERY = 25    # ratings between background retrains


class Library:
    """One library's references (app.RefLibrary) and the labels folder its ratings go to."""

    def __init__(self, name: str, data: Path, labels: Path):
        if not re.fullmatch(r"\w+", name):
            raise ValueError(f"Library name {name!r}: letters, digits and _ only.")
        self.name, self.data, self.labels = name, Path(data).resolve(), Path(labels).resolve()
        self.refs = app.RefLibrary(self.data)
        self.refs.review_path = self.labels / "reference_reviews.jsonl"
        self._osu = None

    def link(self, r) -> str:
        """The page a face's image came from. osu! rows have no url in final.csv: their beatmap
        set is the Songs folder the background was copied from (sources.csv origin)."""
        if r.get("url"):
            return r["url"]
        if r.get("origin") == "osu":
            if self._osu is None:
                self._osu = {}
                path = self.data / "sources.csv"
                if path.exists():
                    with path.open(encoding="utf-8") as fh:
                        for row in csv.DictReader(fh):
                            folder = Path((row.get("origin") or "").replace("\\", "/")).parent.name
                            if row.get("source") == "osu" and (m := re.match(r"\d+", folder)):
                                self._osu[row["id"]] = m[0]
            beatmapset = self._osu.get(str(r["id"]))
            return f"https://osu.ppy.sh/beatmapsets/{beatmapset}" if beatmapset else ""
        return f"https://danbooru.donmai.us/posts/{r['id']}" if r.get("origin") == "danbooru" else ""


def train_all(libs) -> str:
    """Retrain the quality model over every library with embeddings and rescore every face
    (quality_model train --write). Returns its report."""
    from manneko.pipeline import quality_model as qm
    usable = [(lib.data, lib.labels) for lib in libs if (lib.data / "quality_embed.npz").exists()]
    if not usable:
        raise RuntimeError("No library has quality embeddings yet: run hq quality once first.")
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        qm.do_train(argparse.Namespace(libs=usable, write=True))
    return out.getvalue()


def summarize(report: str) -> dict | None:
    """The overall row of a training report: ratings, model and detail-only scores."""
    m = re.search(r"^overall\s+(\d+)\s+(-?[\d.]+)\s+(-?[\d.]+)\s+(\d+)%\s+(\d+)%", report, re.M)
    if not m:
        return None
    return {"n": int(m[1]), "rho": float(m[2]), "edge_rho": float(m[3]),
            "pairs": int(m[4]) / 100, "edge_pairs": int(m[5]) / 100}


class Rater:
    def __init__(self, libraries, retrain_every=RETRAIN_EVERY, train=train_all, seed=None):
        self.libs = {lib.name: lib for lib in libraries}
        self.retrain_every = retrain_every
        self.train = train
        self.rng = random.Random(seed)
        self._lock = threading.Lock()
        self.served: set[str] = set()   # handed to the page and not rated yet (or Not sure)
        self.turn = 0                    # faces picked so far: explore turns, taking turns
        self.version = 0                 # bumped by each retrain: the page drops faces it queued
        self.since_train = 0
        self._thread: threading.Thread | None = None
        self.report, self.error = "", ""
        stamps = [p.stat().st_mtime for lib in self.libs.values()
                  if (p := lib.data / "quality_pred.csv").exists()]
        self.trained_at = max(stamps) if stamps else None

    # ---- picking ----------------------------------------------------------

    def _open(self):
        """(edge, every) unrated faces as (key, library, ref): edge holds the ones the model is
        least sure of (no model yet: medium detail), every holds all of them."""
        faces = []
        for lib in self.libs.values():
            rated = app.quality_ratings(lib.labels)
            hidden = app.hidden_faces(lib.refs.review_path)
            for r in lib.refs.refs():
                key = f"{lib.name}:{r['key']}"
                if r.get("metrics") and r["key"] not in rated and r["key"] not in hidden and key not in self.served:
                    faces.append((key, lib, r))
        modelled = sorted((f for f in faces if f[2].get("qp") is not None), key=lambda f: abs(f[2]["qp"] - KEEP_EDGE))
        if modelled:
            in_band = sum(abs(f[2]["qp"] - KEEP_EDGE) <= KEEP_BAND for f in modelled)
            edge = modelled[:max(in_band, MIN_POOL)]
        else:
            edge = [f for f in faces if f[2].get("detail") == "medium"]
        return edge, faces

    def _draw(self, pool, taken):
        for _ in range(20):
            f = self.rng.choice(pool)
            if f[0] not in taken:
                return f
        return next((f for f in pool if f[0] not in taken), None)

    def next(self, n=5, release=()) -> dict:
        """Up to n faces to ask about. release: faces the page queued and dropped unasked."""
        with self._lock:
            self.served.difference_update(release)
            edge, every = self._open()
            by_source: dict[str, list] = {}
            for f in edge:
                by_source.setdefault(f[2].get("origin") or "danbooru", []).append(f)
            sources = sorted(by_source)
            items, taken = [], set()
            while len(items) < n and len(taken) < len(every):
                self.turn += 1
                explore = self.turn % EXPLORE == 0 or not sources
                f = None
                if not explore:
                    for step in range(len(sources)):   # this turn's source, or the next one with faces left
                        pool = by_source[sources[(self.turn + step) % len(sources)]]
                        if (f := self._draw(pool, taken)):
                            break
                if f is None:
                    f, explore = self._draw(every, taken), True
                if f is None:
                    break
                taken.add(f[0])
                items.append(self._item(f, edge=not explore))
            self.served.update(taken)
            return {"items": items, "status": self._status()}

    @staticmethod
    def _item(face, edge):
        key, lib, r = face
        return {"key": key, "lib": lib.name, "id": r["id"], "bbox": r.get("bbox"), "qp": r.get("qp"),
                "origin": r.get("origin") or "danbooru", "url": lib.link(r),
                "artist": r.get("artist") or "", "characters": r.get("characters") or "",
                "metrics": r.get("metrics"), "edge": edge}

    # ---- rating and retraining -------------------------------------------

    def rate(self, key, rating) -> dict:
        if not isinstance(key, str) or rating not in ("good", "poor"):
            raise ValueError("Choose a face and Keep or Skip.")
        name, _, local = key.partition(":")
        lib = self.libs.get(name)
        if lib is None:
            raise ValueError(f"Unknown library in {key!r}.")
        lib.refs.refs()
        ref = lib.refs._by_key.get(local)
        if not ref or len(ref.get("bbox") or ()) != 4:
            raise ValueError("This face is no longer in the collection.")
        with self._lock:
            app.save_quality(lib.labels, local, ref, rating, via="keep")
            self.served.discard(key)
            self.since_train += 1
            due = self.since_train >= self.retrain_every
        if due:
            self.retrain()
        return self.status()

    def training(self) -> bool:
        return bool(self._thread and self._thread.is_alive())

    def retrain(self, wait=False) -> dict:
        with self._lock:
            if not self.training():
                self.since_train = 0
                self.error = ""
                self._thread = threading.Thread(target=self._run_training, daemon=True)
                self._thread.start()
            thread = self._thread
        if wait:
            thread.join()
        return self.status()

    def _run_training(self):
        try:
            report = self.train(list(self.libs.values()))
        except Exception as e:   # keep rating; the page shows the error
            with self._lock:
                self.error = f"{type(e).__name__}: {e}"
            return
        with self._lock:
            self.report, self.trained_at = report, time.time()
            self.version += 1

    def status(self) -> dict:
        with self._lock:
            return self._status()

    def _status(self) -> dict:
        return {"version": self.version, "training": self.training(), "since_train": self.since_train,
                "retrain_every": self.retrain_every, "trained_at": self.trained_at, "error": self.error,
                "summary": summarize(self.report),
                "rated": {name: len(app.quality_ratings(lib.labels)) for name, lib in self.libs.items()}}


def make_handler(rater: Rater):
    class Handler(BaseHTTPRequestHandler):
        def log_request(self, code="-", size="-"):
            if str(getattr(code, "value", code)).startswith(("4", "5")):
                super().log_request(code, size)

        def _send(self, status, body: bytes, content_type: str, cache="no-store"):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", cache)
            self.end_headers()
            self.wfile.write(body)

        def _json(self, status, obj):
            self._send(status, json.dumps(obj).encode("utf-8"), "application/json")

        def _body(self):
            length = int(self.headers.get("Content-Length") or 0)
            if not 0 < length < 1 << 16:
                raise ValueError("Bad request body.")
            return json.loads(self.rfile.read(length))

        def do_GET(self):
            route, _, query = self.path.partition("?")
            params = parse_qs(query)
            try:
                if route == "/api/next":
                    n = max(1, min(20, int(params.get("n", ["5"])[0])))
                    release = [k for k in params.get("release", [""])[0].split(",") if k]
                    return self._json(HTTPStatus.OK, rater.next(n, release))
                if route == "/api/status":
                    return self._json(HTTPStatus.OK, rater.status())
                if m := re.fullmatch(r"/image/(\w+)/(\d+)", route):
                    lib = rater.libs.get(m[1])
                    found = lib.refs.image(int(m[2])) if lib else None
                    if found is None:
                        return self._send(HTTPStatus.NOT_FOUND, b"Not found", "text/plain")
                    return self._send(HTTPStatus.OK, *found, cache="max-age=3600")
            except Exception as e:
                self.log_error("Error handling %s: %r", self.path, e)
                return self._json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"{type(e).__name__}: {e}"})
            rel = unquote(route).lstrip("/") or "rate.html"
            path = (app.WEB_DIR / rel).resolve()
            if app.WEB_DIR not in path.parents or not path.is_file():
                return self._send(HTTPStatus.NOT_FOUND, b"Not found", "text/plain")
            self._send(HTTPStatus.OK, path.read_bytes(),
                       app.CONTENT_TYPES.get(path.suffix.lower(), "application/octet-stream"))

        def do_POST(self):
            try:
                if self.path == "/api/rate":
                    body = self._body()
                    return self._json(HTTPStatus.OK, rater.rate(body.get("key"), body.get("rating")))
                if self.path == "/api/retrain":
                    return self._json(HTTPStatus.OK, rater.retrain())
                self._json(HTTPStatus.NOT_FOUND, {"error": "Unknown endpoint"})
            except ValueError as e:
                self._json(HTTPStatus.BAD_REQUEST, {"error": str(e)})
            except Exception as e:
                self.log_error("Error handling %s: %r", self.path, e)
                self._json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"{type(e).__name__}: {e}"})

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--library", nargs=3, action="append", required=True, metavar=("NAME", "DATA", "LABELS"),
                    help="a library to rate: a short name, its data folder and its labels folder (repeat)")
    ap.add_argument("--port", type=int, default=8011)
    ap.add_argument("--retrain-every", type=int, default=RETRAIN_EVERY)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()
    sys.stdout.reconfigure(errors="replace")

    rater = Rater([Library(*spec) for spec in args.library], retrain_every=args.retrain_every)
    for lib in rater.libs.values():
        print(f"{lib.name}: {len(lib.refs.refs()):,} references in {lib.data}, ratings in {lib.labels}", flush=True)
    ThreadingHTTPServer.allow_reuse_address = sys.platform != "win32"
    try:
        server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(rater))
    except OSError:
        sys.exit(f"Port {args.port} is already in use; pick another with --port.")
    url = f"http://127.0.0.1:{args.port}/"
    print(f"Keep / skip, every library: {url}  (Ctrl+C to stop)", flush=True)
    if not args.no_browser:
        threading.Timer(0.5, webbrowser.open, (url,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()

"""Serve dist/manneko the way worker.js does, for checking the public build before deploying.

    .venv-gpu/Scripts/python.exe deploy/manneko/preview.py [--port 8030]   ->  http://127.0.0.1:8030/manneko/
"""
import argparse
import mimetypes
import re
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SITE = ROOT / "dist/manneko/site"
OBJECTS = {}
for line in (ROOT / "dist/manneko/upload-list.tsv").read_text(encoding="utf8").splitlines():
    key, path, ctype = line.split("\t")
    OBJECTS[key] = (Path(path), ctype)
mimetypes.add_type("text/javascript", ".js")
mimetypes.add_type("font/woff2", ".woff2")


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path == "/manneko":
            self.send_response(301); self.send_header("Location", "/manneko/"); self.end_headers(); return
        if not path.startswith("/manneko/"):
            return self.send_error(HTTPStatus.NOT_FOUND)
        rel = path[len("/manneko/"):] or "index.html"
        if rel in OBJECTS:
            file, ctype = OBJECTS[rel]
        elif re.fullmatch(r"(img|thumb)/.*", rel):
            return self.send_error(HTTPStatus.NOT_FOUND)
        else:
            file = (SITE / rel).resolve()
            if SITE.resolve() not in file.parents or not file.is_file():
                return self.send_error(HTTPStatus.NOT_FOUND)
            ctype = mimetypes.guess_type(file.name)[0] or "application/octet-stream"
        data = file.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        # The same caching as worker.js: pictures a week, versioned files for good, the rest 5 minutes.
        query = self.path.partition("?")[2]
        fixed = re.search(r"(^|&)v=", query) and not rel.endswith(".html")
        self.send_header("Cache-Control", "public, max-age=604800" if rel in OBJECTS
                         else "public, max-age=31536000, immutable" if fixed else "public, max-age=300")
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8030)
    port = ap.parse_args().port
    print(f"http://127.0.0.1:{port}/manneko/", flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()

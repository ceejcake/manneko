"""Upload the images in dist/manneko/upload-list.tsv to the R2 bucket "manneko".

Python standard library only (S3 API, signature v4). Credentials come from deploy/manneko/r2.env
(gitignored), which you fill in from the Cloudflare dashboard (R2 > Manage API tokens):

    R2_ACCOUNT_ID=...
    R2_ACCESS_KEY_ID=...
    R2_SECRET_ACCESS_KEY=...

Resumable: finished files go to dist/manneko/uploaded.txt with their size and modified time, and
are skipped next time unless the file changed; --all re-sends everything.

    .venv-gpu/Scripts/python.exe deploy/manneko/upload_r2.py [--dry-run] [--limit N] [--all]
"""
from __future__ import annotations

import argparse
import hashlib
import hmac
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LIST = ROOT / "dist/manneko/upload-list.tsv"
DONE = ROOT / "dist/manneko/uploaded.txt"
BUCKET = "manneko"


def load_env() -> dict:
    env = {}
    path = HERE / "r2.env"
    if path.exists():
        for line in path.read_text(encoding="utf8").splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                env[k.strip()] = v.strip().strip('"')
    missing = [k for k in ("R2_ACCOUNT_ID", "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY") if not env.get(k)]
    if missing:
        sys.exit(f"Fill in {', '.join(missing)} in {path} (see this script's docstring).")
    return env


def _hmac(key: bytes, msg: str) -> bytes:
    return hmac.new(key, msg.encode(), hashlib.sha256).digest()


def put(env: dict, key: str, body: bytes, ctype: str) -> None:
    host = f"{env['R2_ACCOUNT_ID']}.r2.cloudflarestorage.com"
    path = f"/{BUCKET}/{quote(key, safe='/')}"
    now = datetime.now(timezone.utc)
    amz, day = now.strftime("%Y%m%dT%H%M%SZ"), now.strftime("%Y%m%d")
    payload = hashlib.sha256(body).hexdigest()
    signed = {"content-type": ctype, "host": host, "x-amz-content-sha256": payload, "x-amz-date": amz}
    names = ";".join(sorted(signed))
    canonical = "\n".join(["PUT", path, "", "".join(f"{k}:{signed[k]}\n" for k in sorted(signed)), names, payload])
    scope = f"{day}/auto/s3/aws4_request"
    to_sign = "\n".join(["AWS4-HMAC-SHA256", amz, scope, hashlib.sha256(canonical.encode()).hexdigest()])
    k = _hmac(_hmac(_hmac(_hmac(("AWS4" + env["R2_SECRET_ACCESS_KEY"]).encode(), day), "auto"), "s3"), "aws4_request")
    signature = hmac.new(k, to_sign.encode(), hashlib.sha256).hexdigest()
    headers = {"Content-Type": ctype, "x-amz-content-sha256": payload, "x-amz-date": amz,
               "Cache-Control": "public, max-age=604800",
               "Authorization": f"AWS4-HMAC-SHA256 Credential={env['R2_ACCESS_KEY_ID']}/{scope}, "
                                f"SignedHeaders={names}, Signature={signature}"}
    req = urllib.request.Request(f"https://{host}{path}", data=body, method="PUT", headers=headers)
    with urllib.request.urlopen(req, timeout=60) as res:
        if res.status != 200:
            raise RuntimeError(f"HTTP {res.status}")


def stamp(path: str) -> str:
    st = Path(path).stat()
    return f"{st.st_size}:{st.st_mtime_ns}"


def write_done(done: dict) -> None:
    tmp = DONE.with_suffix(".tmp")
    tmp.write_text("".join(f"{k}\t{v}\n" for k, v in done.items()), encoding="utf8")
    tmp.replace(DONE)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="count what would be sent; no credentials needed")
    ap.add_argument("--limit", type=int, default=0, help="send at most N objects (a first test)")
    ap.add_argument("--all", action="store_true", help="ignore uploaded.txt and send everything")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    rows = [line.split("\t") for line in LIST.read_text(encoding="utf8").splitlines() if line]
    sig = {key: stamp(path) for key, path, _ in rows}
    # uploaded.txt: "key<TAB>size:mtime" per sent file; a file whose stamp changed is sent again.
    # A line with no stamp (older format) counts as current and gets today's stamp.
    done = {}
    if DONE.exists() and not args.all:
        for line in DONE.read_text(encoding="utf8").splitlines():
            key, _, st = line.partition("\t")
            if key:
                done[key] = st or sig.get(key, "")
    todo = [r for r in rows if done.get(r[0]) != sig[r[0]]]
    changed = sum(1 for r in todo if r[0] in done)
    if args.limit:
        todo = todo[:args.limit]
    size = sum(Path(p).stat().st_size for _, p, _ in todo)
    print(f"{len(rows):,} objects listed, {len(rows) - len(todo):,} up to date, "
          f"sending {len(todo):,} ({changed:,} changed; {size / 2**30:.2f} GB)")
    if args.dry_run:
        return
    if not todo:
        write_done(done)
        return
    env = load_env()

    lock, failed, sent, t0 = threading.Lock(), [], [0], time.time()
    write_done(done)  # upgrades older lines; files sent below are appended as they finish
    with DONE.open("a", encoding="utf8") as log:
        def send(row):
            key, path, ctype = row
            body = Path(path).read_bytes()
            for attempt in range(4):
                try:
                    put(env, key, body, ctype)
                    break
                except urllib.error.HTTPError as e:
                    if e.code in (400, 401, 403):  # bad credentials or bucket: retrying won't help
                        detail = e.read().decode(errors="replace")[:300]
                        raise SystemExit(f"R2 refused {key}: HTTP {e.code} {detail}")
                    err = e
                except (urllib.error.URLError, TimeoutError, RuntimeError, ConnectionError) as e:
                    err = e
                time.sleep(2 ** attempt)
            else:
                with lock:
                    failed.append(f"{key}: {err}")
                return
            with lock:
                log.write(f"{key}\t{sig[key]}\n")
                sent[0] += 1
                if sent[0] % 1000 == 0 or sent[0] == len(todo):
                    log.flush()
                    rate = sent[0] / (time.time() - t0)
                    print(f"  {sent[0]:,}/{len(todo):,}  {rate:.0f}/s  ETA {(len(todo) - sent[0]) / rate / 60:.0f} min", flush=True)

        with ThreadPoolExecutor(args.workers) as ex:
            list(ex.map(send, todo))
    print(f"done: {sent[0]:,} sent, {len(failed)} failed" + (f", e.g. {failed[:3]}" if failed else ""))


if __name__ == "__main__":
    main()

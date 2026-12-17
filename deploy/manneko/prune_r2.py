"""Delete the public site's images in the R2 bucket that the current build no longer uses.

Compares every object under img/ and thumb/ (full views and grid crops) with
dist/manneko/upload-list.tsv from the last build.py run. Nothing else in the bucket is looked at:
train/ (the phone training page) is left alone. Dry run unless --delete; run it only after the
new build is uploaded and deployed, so the live page never asks for a deleted file. Everything
deleted can be made again from the local libraries by build.py.

    .venv-gpu/Scripts/python.exe deploy/manneko/prune_r2.py            # what would go
    .venv-gpu/Scripts/python.exe deploy/manneko/prune_r2.py --delete   # delete it
"""
from __future__ import annotations

import argparse
import sys
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import upload_r2  # noqa: E402
from train_import import r2  # noqa: E402  (signed S3 request)

PREFIXES = ("img/", "thumb/")
LIST = HERE.parents[1] / "dist" / "manneko" / "upload-list.tsv"


def listing(env: dict, prefix: str) -> dict[str, int]:
    """key -> size of every object under prefix."""
    out, token = {}, None
    while True:
        q = {"list-type": "2", "prefix": prefix, "max-keys": "1000"}
        if token:
            q["continuation-token"] = token
        root = ET.fromstring(r2(env, "GET", query=q))
        ns = root.tag.split("}")[0] + "}" if root.tag.startswith("{") else ""
        for c in root.iter(f"{ns}Contents"):
            out[c.findtext(f"{ns}Key")] = int(c.findtext(f"{ns}Size") or 0)
        if root.findtext(f"{ns}IsTruncated") != "true":
            return out
        token = root.findtext(f"{ns}NextContinuationToken")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--delete", action="store_true", help="delete (default: only report)")
    args = ap.parse_args()
    wanted = {line.split("\t")[0] for line in LIST.read_text(encoding="utf8").splitlines() if line.strip()}
    if not wanted:
        sys.exit(f"{LIST} is empty: run build.py first")
    env = upload_r2.load_env()
    stored = {}
    for prefix in PREFIXES:
        stored.update(listing(env, prefix))
    gone = sorted(k for k in stored if k not in wanted)
    missing = sorted(k for k in wanted if k not in stored)
    print(f"R2: {len(stored):,} site objects ({sum(stored.values()) / 2**30:.2f} GB); the build uses {len(wanted):,}")
    for prefix in PREFIXES:
        n = [k for k in gone if k.startswith(prefix)]
        print(f"  {prefix:7s} not used: {len(n):,} ({sum(stored[k] for k in n) / 2**30:.2f} GB)")
    if missing:
        print(f"  {len(missing):,} objects the build uses are not in R2 yet, e.g. {missing[:3]}: run upload_r2.py first")
        if args.delete:
            sys.exit("Not deleting while the upload is incomplete.")
    if not args.delete:
        print("Dry run: nothing deleted (--delete deletes).")
        return

    def drop(key: str) -> str | None:
        for attempt in range(4):   # R2 resets some connections under load: try again
            try:
                r2(env, "DELETE", key)
                return None
            except Exception as e:   # noqa: BLE001  report and go on
                error = f"{key}: {e}"
                time.sleep(2 ** attempt)
        return error

    with ThreadPoolExecutor(8) as ex:
        errors = [e for e in ex.map(drop, gone) if e]
    print(f"Deleted {len(gone) - len(errors):,} objects" + (f"; {len(errors)} failed, e.g. {errors[:2]}" if errors else ""))
    upload_r2_done = HERE.parents[1] / "dist" / "manneko" / "uploaded.txt"
    if upload_r2_done.exists():   # forget them, so a later build that needs one again re-sends it
        keep = [l for l in upload_r2_done.read_text(encoding="utf8").splitlines() if l.split("\t")[0] not in set(gone)]
        upload_r2_done.write_text("\n".join(keep) + ("\n" if keep else ""), encoding="utf8")


if __name__ == "__main__":
    main()

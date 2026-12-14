"""High-quality library helpers (pixiv + osu! backgrounds): dHash, osu! parsing, held-out split."""
import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import tempfile
from pathlib import Path

import cv2
import numpy as np

from manneko import ROOT

HQ = ROOT / "data_hq"
HQ_LABELS = ROOT / "labels_hq"
IMPORT_DIST = 6
SPLIT_DIST = 8
MIN_SHORT = 768
MAX_LONG = 1200
OSU_BASE = 9_000_000_000


def dhash(img):
    """64-bit difference hash of a BGR (or grey) image."""
    grey = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(grey, (9, 8), interpolation=cv2.INTER_AREA)
    bits = (small[:, :-1] > small[:, 1:]).flatten()
    value = 0
    for b in bits:
        value = (value << 1) | int(b)
    return value


def hamming(a, b):
    return bin(a ^ b).count("1")


def osu_background(text):
    """Filename from the first `0,0,"name"` line in [Events], else None."""
    in_events = False
    for line in text.lstrip("﻿").splitlines():
        line = line.strip()
        if line.startswith("["):
            in_events = line.lower() == "[events]"
            continue
        if not in_events:
            continue
        m = re.match(r'0\s*,\s*0\s*,\s*"([^"]+)"', line)
        if m:
            return m.group(1)
    return None


def osu_creator(text):
    m = re.search(r"^Creator:(.*)$", text, re.MULTILINE)
    return m.group(1).strip() if m else ""


def assign_splits(labels, hashes, split):
    """Add new label sha1s to split['assigned']; existing entries never change."""
    assigned = split.setdefault("assigned", {})
    split.setdefault("rounds", [])
    for lab in labels:
        sha = lab["sha1"]
        if sha in assigned or sha not in hashes:
            continue
        h = hashes[sha]
        mode = (lab.get("source") or {}).get("mode")
        if mode == "random":
            kind = "random"
        else:
            kind = None
            for want in (("heldout", "random"), ("train",)):
                if any(e["split"] in want and hamming(h, e["hash"]) <= SPLIT_DIST
                       for e in assigned.values()):
                    kind = "heldout" if want[0] == "heldout" else "train"
                    break
            if kind is None:
                kind = "heldout" if int(sha[:8], 16) % 5 == 0 else "train"
        assigned[sha] = {"hash": h, "split": kind}
    return split


def load_split(path):
    path = Path(path)
    if not path.exists():
        return {"assigned": {}, "rounds": []}
    return json.loads(path.read_text(encoding="utf-8"))


def save_split(path, split):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(split, f, indent=1)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


# ---------------------------------------------------------------------------
# Import: pixiv + osu! backgrounds into data_hq
# ---------------------------------------------------------------------------

SOURCE_COLS = ["id", "source", "url", "artist", "title", "rank", "year",
               "dhash", "origin"]
MANIFEST_COLS = ["sha1", "id", "beatmapset", "creator"]
SELECTION_COLS = ["id", "artist", "characters", "copyrights", "url"]


def read_image(path):
    """Decode a (possibly non-ASCII) path to BGR, or None if unreadable."""
    try:
        buf = np.fromfile(str(path), np.uint8)
        if buf.size == 0:
            return None
        return cv2.imdecode(buf, cv2.IMREAD_COLOR)
    except Exception:
        return None


def encode_jpeg(img):
    """JPEG bytes with the long side capped at MAX_LONG."""
    h, w = img.shape[:2]
    if max(h, w) > MAX_LONG:
        k = MAX_LONG / max(h, w)
        img = cv2.resize(img, (max(1, round(w * k)), max(1, round(h * k))),
                         interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if not ok:
        raise ValueError("jpeg encode failed")
    return buf


class HashIndex:
    """All imported dHashes, for a vectorised near-duplicate test."""

    def __init__(self, hashes=()):
        hashes = list(hashes)
        self.arr = np.zeros(max(1024, 2 * len(hashes)), np.uint64)
        self.n = 0
        for h in hashes:
            self.add(h)

    def add(self, h):
        if self.n == len(self.arr):
            self.arr = np.concatenate([self.arr, np.zeros_like(self.arr)])
        self.arr[self.n] = np.uint64(h)
        self.n += 1

    def near(self, h, dist=IMPORT_DIST):
        if not self.n:
            return False
        bits = np.bitwise_count(self.arr[:self.n] ^ np.uint64(h))
        return bool((bits <= dist).any())


def _read_rows(path):
    if not Path(path).exists():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _append_row(path, cols, row):
    path = Path(path)
    new = not path.exists() or path.stat().st_size == 0
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        if new:
            w.writeheader()
        w.writerow({c: row.get(c, "") for c in cols})


def write_selection(data):
    """Rewrite selection.csv from sources.csv (both sources included)."""
    data = Path(data)
    rows = _read_rows(data / "sources.csv")
    tmp = data / "selection.csv.tmp"
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=SELECTION_COLS)
        w.writeheader()
        for r in rows:
            w.writerow({"id": r["id"], "artist": r["artist"],
                        "characters": "", "copyrights": "", "url": r["url"]})
    os.replace(tmp, data / "selection.csv")


def _resolve_ci(folder, name):
    """Path under folder for `name`, matching each part case-insensitively."""
    cur = Path(folder)
    for part in re.split(r"[\\/]+", name):
        if not part:
            continue
        if (cur / part).exists():
            cur = cur / part
            continue
        try:
            hit = next((e for e in os.listdir(cur)
                        if e.lower() == part.lower()), None)
        except OSError:
            return None
        if hit is None:
            return None
        cur = cur / hit
    return cur if cur.is_file() else None


def _short(img):
    return min(img.shape[:2])


def _write_atomic(dest, buf):
    tmp = Path(str(dest) + ".part")
    buf.tofile(str(tmp))
    os.replace(tmp, dest)


def import_osu(songs, data, quiet=False):
    songs, data = Path(songs), Path(data)
    (data / "images").mkdir(parents=True, exist_ok=True)
    sources_path = data / "sources.csv"
    manifest_path = data / "osu_manifest.csv"
    sources = _read_rows(sources_path)
    manifest = _read_rows(manifest_path)
    known = {m["sha1"]: int(m["id"]) for m in manifest}
    source_ids = {r["id"] for r in sources}
    next_n = max([int(m["id"]) - OSU_BASE + 1 for m in manifest], default=0)
    index = HashIndex(int(r["dhash"]) for r in sources if r["dhash"])
    counts = dict(imported=0, duplicate=0, small=0, unreadable=0,
                  no_background=0, known=0)
    seen_files = set()
    for osu in sorted(songs.glob("*/*.osu")):
        folder = osu.parent
        try:
            text = osu.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            counts["no_background"] += 1
            continue
        name = osu_background(text)
        path = _resolve_ci(folder, name) if name else None
        if path is None:
            counts["no_background"] += 1
            continue
        if path in seen_files:
            continue
        seen_files.add(path)
        try:
            raw = path.read_bytes()
        except OSError:
            counts["unreadable"] += 1
            continue
        sha = hashlib.sha1(raw).hexdigest()
        heal_id = None
        if sha in known:
            # manifest -> sources row -> image: a crash between them leaves a
            # known sha with a missing row or image; finish it here
            if (str(known[sha]) in source_ids
                    and (data / "images" / f"{known[sha]}.jpg").exists()):
                counts["known"] += 1
                continue
            heal_id = known[sha]
        img = None
        if raw:
            try:
                img = cv2.imdecode(np.frombuffer(raw, np.uint8),
                                   cv2.IMREAD_COLOR)
            except Exception:
                img = None
        if img is None:
            counts["unreadable"] += 1
            continue
        if _short(img) < MIN_SHORT:
            counts["small"] += 1
            continue
        h = dhash(img)
        if heal_id is None and index.near(h):
            counts["duplicate"] += 1
            continue
        try:
            buf = encode_jpeg(img)
        except Exception:
            counts["unreadable"] += 1
            continue
        if heal_id is None:
            img_id = OSU_BASE + next_n
            next_n += 1
            known[sha] = img_id
            _append_row(manifest_path, MANIFEST_COLS, {
                "sha1": sha, "id": img_id, "beatmapset": folder.name,
                "creator": osu_creator(text)})
        else:
            img_id = heal_id
        if str(img_id) not in source_ids:
            _append_row(sources_path, SOURCE_COLS, {
                "id": img_id, "source": "osu", "title": folder.name,
                "dhash": h, "origin": str(path)})
            source_ids.add(str(img_id))
            index.add(h)
        _write_atomic(data / "images" / f"{img_id}.jpg", buf)
        counts["imported"] += 1
    write_selection(data)
    if not quiet:
        print("import-osu:", counts)
    return counts


def import_pixiv(src_images, rankings, data, quiet=False):
    src_images, rankings, data = Path(src_images), Path(rankings), Path(data)
    from manneko.pipeline.pixiv_ranking import load_works
    works = load_works(rankings.parent.parent) if rankings.exists() else {}
    if src_images.resolve() == (data / "images").resolve():
        raise ValueError(f"--src must not be the library's own images folder: {src_images}")
    (data / "images").mkdir(parents=True, exist_ok=True)
    dup_dir = data / "duplicates"
    sources_path = data / "sources.csv"
    sources = _read_rows(sources_path)
    present = {r["id"] for r in sources}
    index = HashIndex(int(r["dhash"]) for r in sources if r["dhash"])
    counts = dict(imported=0, duplicate=0, small=0, unreadable=0, present=0,
                  conflict=0)
    for src in sorted(src_images.glob("*.jpg")):
        if not src.stem.isdigit():
            continue
        dest = data / "images" / src.name
        heal = src.stem in present
        if heal and dest.exists():
            counts["present"] += 1
            continue
        if not heal and dest.exists():
            print(f"  {dest} exists without a sources.csv row; leaving {src.name}")
            counts["conflict"] += 1
            continue
        img = read_image(src)
        if img is None:
            counts["unreadable"] += 1
            continue
        if not heal:
            w = works.get(int(src.stem), {})
            # pixiv files are 1200 px "master" renditions: judge the original
            try:
                short = min(int(w["width"]), int(w["height"]))
            except (KeyError, TypeError, ValueError):
                short = _short(img)
            if short < MIN_SHORT:
                counts["small"] += 1
                continue
            h = dhash(img)
            if index.near(h):
                dup_dir.mkdir(parents=True, exist_ok=True)
                dup = dup_dir / src.name
                if dup.exists():
                    dup = dup_dir / f"{src.stem}_{src.stat().st_size}.jpg"
                shutil.move(str(src), str(dup))
                counts["duplicate"] += 1
                continue
            # row first, then the file: a crash in between is finished on rerun
            _append_row(sources_path, SOURCE_COLS, {
                "id": src.stem, "source": "pixiv",
                "url": f"https://www.pixiv.net/artworks/{src.stem}",
                "artist": w.get("user_name") or "", "title": w.get("title") or "",
                "rank": w.get("best_rank", ""),
                "year": (w.get("first_date") or "")[:4], "dhash": h,
                "origin": f"https://www.pixiv.net/artworks/{src.stem}"})
            index.add(h)
            present.add(src.stem)
        if max(img.shape[:2]) > MAX_LONG:
            _write_atomic(dest, encode_jpeg(img))
            src.unlink()
        else:
            shutil.move(str(src), str(dest))
        counts["imported"] += 1
    write_selection(data)
    if not quiet:
        print("import-pixiv:", counts)
    return counts


# ---------------------------------------------------------------------------
# Measure: poses, crops, network, fusion
# ---------------------------------------------------------------------------

def default_net():
    return "pose_net_hq" if (ROOT / "models" / "pose_net"
                             / "pose_net_hq.pt").exists() else "pose_net"


def _run_step(name, args):
    import subprocess
    import sys
    print(f"== measure: {name}", flush=True)
    r = subprocess.run([sys.executable, *map(str, args)], cwd=str(ROOT))
    if r.returncode:
        raise SystemExit(f"measure: step '{name}' failed (exit {r.returncode})")


def _select(data, pose):
    import argparse as _ap
    from manneko.pipeline import danbooru_pipeline
    old = danbooru_pipeline.DATA
    danbooru_pipeline.DATA = Path(data).resolve()
    try:
        danbooru_pipeline.cmd_select(_ap.Namespace(
            pose=str(pose), min_face_score=0.7, min_points=9,
            max_error=0.15, keep_ambiguous=False))
    finally:
        danbooru_pipeline.DATA = old


def measure(data, net):
    data = Path(data).resolve()
    template = ROOT / "data" / "template_fitted.json"
    est = ["-m", "manneko.pose.estimate_pose", data / "images"]
    _run_step("estimate_pose", est + ["-o", data / "pose", "--no-overlays"])
    _run_step("estimate_pose (fitted)", est + [
        "-o", data / "pose_fitted", "--no-overlays", "--template", template])
    print("== measure: select", flush=True)
    _select(data, data / "pose")
    _run_step("scan_detail", ["-m", "manneko.pipeline.scan_detail",
                              "--data", data])
    _run_step("pose_data real", ["-m", "manneko.pose.pose_data", "real",
                                 "--data", data])
    _run_step("pose_net predict", ["-m", "manneko.pose.pose_net", "predict",
                                   "--data", data, "--name", net])
    _run_step("fuse_pose", ["-m", "manneko.pose.fuse_pose", "--data", data])


def main(argv=None):
    ap = argparse.ArgumentParser(description="High-quality library tools")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("import-pixiv", help="move downloaded pixiv images in")
    p.add_argument("--data", type=Path, default=HQ)
    p.add_argument("--src", type=Path, default=ROOT / "data_hq" / "incoming")
    p.add_argument("--rankings", type=Path,
                   default=ROOT / "data" / "pixiv" / "rankings.jsonl")
    p.set_defaults(fn=lambda a: import_pixiv(a.src, a.rankings, a.data))
    p = sub.add_parser("import-osu", help="import osu! beatmap backgrounds")
    p.add_argument("--data", type=Path, default=HQ)
    p.add_argument("--songs", type=Path, required=True)
    p.set_defaults(fn=lambda a: import_osu(a.songs, a.data))
    p = sub.add_parser("measure", help="poses, crops, network, fusion")
    p.add_argument("--data", type=Path, default=HQ)
    p.add_argument("--net", default=None)
    p.set_defaults(fn=lambda a: measure(a.data, a.net or default_net()))
    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()

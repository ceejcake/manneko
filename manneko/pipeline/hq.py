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
# Twitter likes (data_twitter): local only, like the HQ library. Numbered below the osu! ids.
TWITTER = ROOT / "data_twitter"
TWITTER_LABELS = ROOT / "labels_twitter"
TWITTER_BASE = 8_000_000_000


def source_index(data_dir: Path) -> dict[str, str]:
    """Return library source by image id. Danbooru has no source manifest."""
    path = data_dir / "sources.csv"
    if not path.exists():
        return {}
    with path.open(encoding="utf8", newline="") as fh:
        return {r["id"]: r.get("source") or "" for r in csv.DictReader(fh)}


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


def import_twitter(src, data, quiet=False):
    """Bring filtered Twitter likes (<tweet id>_<n>.jpg) in as <TWITTER_BASE + n>.jpg.

    The files are hard-linked when the folders share a drive (no copy), copied otherwise.
    A file already imported (same name in sources.csv) is skipped, so this can be rerun
    after new likes are added; new ones get the next free ids."""
    import shutil
    src, data = Path(src), Path(data)
    (data / "images").mkdir(parents=True, exist_ok=True)
    sources_path = data / "sources.csv"
    sources = _read_rows(sources_path)
    seen = {r["title"] for r in sources}
    next_id = max([int(r["id"]) + 1 for r in sources], default=TWITTER_BASE)
    counts = dict(imported=0, known=0, unreadable=0)
    for path in sorted(src.glob("*.jpg")):
        if path.name in seen:
            counts["known"] += 1
            continue
        img = read_image(path)
        if img is None:
            counts["unreadable"] += 1
            continue
        dest = data / "images" / f"{next_id}.jpg"
        if dest.exists():
            dest.unlink()
        try:
            os.link(path, dest)
        except OSError:
            shutil.copy2(path, dest)
        tweet = path.stem.split("_")[0]
        _append_row(sources_path, SOURCE_COLS, {
            "id": next_id, "source": "twitter", "url": f"https://x.com/i/status/{tweet}",
            "title": path.name, "dhash": dhash(img), "origin": str(path)})
        seen.add(path.name)
        next_id += 1
        counts["imported"] += 1
    write_selection(data)
    if not quiet:
        print("import-twitter:", counts)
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


def _run_step(name, args, tag="measure"):
    import subprocess
    import sys
    print(f"== {tag}: {name}", flush=True)
    r = subprocess.run([sys.executable, *map(str, args)], cwd=str(ROOT))
    if r.returncode:
        raise SystemExit(f"{tag}: step '{name}' failed (exit {r.returncode})")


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


def tag(data, batch=16, redo=False):
    from manneko.pipeline import layout
    counts = layout.tag_library(Path(data).resolve(), batch, redo=redo)
    print(f"tag: {counts['tagged']} tagged, {counts['excluded']} of them excluded, "
          f"{counts['skipped']} already tagged, {counts['unreadable']} unreadable", flush=True)
    return counts


def measure(data, net):
    data = Path(data).resolve()
    template = ROOT / "data" / "template_fitted.json"
    _run_step("tag", ["-m", "manneko.pipeline.hq", "tag", "--data", data])
    # Haruka tags for images not tagged yet (tags_haruka.csv); skipped without the model files.
    from manneko.pipeline import haruka
    if (haruka.MODEL_DIR / haruka.WEIGHTS).exists():
        _run_step("haruka", ["-m", "manneko.pipeline.haruka", "--data", data])
    # --turns: upside-down and sideways faces too. An output folder measured without it
    # is refused by estimate_pose; move it aside and remeasure.
    est = ["-m", "manneko.pose.estimate_pose", data / "images", "--turns"]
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


# ---------------------------------------------------------------------------
# Round: fine-tune the branch on the HQ labels, promote it past a held-out gate
# ---------------------------------------------------------------------------

MIN_UNSURE = 20
MIN_RANDOM = 30
RANDOM_SLACK = 1.0     # degrees the candidate may lose on the random set
CANDIDATE = "pose_net_hq_candidate"
PROMOTED = "pose_net_hq"


def gate(cur, cand, n_unsure, n_random):
    """Promote the candidate? cur/cand = {"unsure": mean deg, "random": mean deg}."""
    short = []
    if n_unsure < MIN_UNSURE:
        short.append(f"{n_unsure} held-out unsure labels (need {MIN_UNSURE})")
    if n_random < MIN_RANDOM:
        short.append(f"{n_random} random labels (need {MIN_RANDOM})")
    if short:
        return False, "too few labels to promote: " + ", ".join(short)
    worse = cand["random"] - cur["random"]
    if round(worse, 6) > RANDOM_SLACK:
        return False, f"random set worse by {worse:.1f} deg"
    if not cand["unsure"] < cur["unsure"]:
        return False, (f"unsure set not better ({cand['unsure']:.3f} vs "
                       f"{cur['unsure']:.3f} deg)")
    return True, (f"unsure {cur['unsure']:.3f} -> {cand['unsure']:.3f} deg, "
                  f"random {cur['random']:.3f} -> {cand['random']:.3f} deg")


def read_labels(labels):
    path = Path(labels) / "labels.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def label_hashes(rows, labels, assigned):
    """dHash of each label image not yet in the split (the image the app saved, relative
    to the labels folder). Labels whose image is missing or unreadable are left out, so
    they get no split entry and are used nowhere."""
    hashes, missing = {}, set()
    for r in rows:
        sha = r.get("sha1")
        if not sha or sha in assigned or sha in hashes or sha in missing:
            continue
        img = read_image(Path(labels) / r["image"]) if r.get("image") else None
        if img is None:
            missing.add(sha)
            continue
        hashes[sha] = dhash(img)
    if missing:
        print(f"round: {len(missing)} label image(s) missing or unreadable in {labels}: "
              "left out", flush=True)
    return hashes


def _label_sets(rows, split, data):
    """train / heldout / random label rows (latest per key) that have a split entry."""
    from manneko.pose import pose_net as pn
    assigned = split.get("assigned", {})
    return {which: [r for r in pn.human_rows(rows, split, Path(data) / "images", which)
                    if r.get("sha1") in assigned]
            for which in ("train", "heldout", "random")}


def label_crops(rows, picked, data):
    """Crops of the picked rows from <data>/crops/labels.npy (one crop per labels.jsonl
    row), and the rows kept. Rows saved after the crops were cut, and blank crops (image
    missing when cut), are skipped."""
    path, index_path = Path(data) / "crops/labels.npy", Path(data) / "crops/labels_index.json"
    if not picked:
        return None, []
    if not path.exists() or not index_path.exists():
        print(f"round: no label crops in {path.parent}: {len(picked)} labels not scored", flush=True)
        return None, []
    crops = np.load(path, mmap_mode="r")
    index = json.loads(index_path.read_text(encoding="utf-8"))
    pos = {id(r): i for i, r in enumerate(rows)}
    keep, kept = [], []
    for r in picked:
        i = pos[id(r)]
        if i < len(crops) and i < len(index) and index[i] == r.get("sha1") and crops[i].any():
            keep.append(i)
            kept.append(r)
    if len(kept) < len(picked):
        print(f"round: {len(picked) - len(kept)} labels without a crop (not yet cut, or "
              "image missing) left out of scoring", flush=True)
    return (np.ascontiguousarray(crops[keep]) if keep else None), kept


def _danbooru_random():
    """Crops and items of the Danbooru random-queue labels (information only), or None."""
    from manneko.pose import pose_net as pn
    if not (ROOT / "data/crops/labels.npy").exists():
        print("round: data/crops/labels.npy missing: Danbooru random labels not scored "
              "(run pose_data labels)", flush=True)
        return None
    old = pn.DATA, pn.LABELS
    pn.DATA, pn.LABELS = ROOT / "data", ROOT / "labels"
    try:
        crops, items = pn.load_human()
    finally:
        pn.DATA, pn.LABELS = old
    sel = [i for i, it in enumerate(items) if it["mode"] == "random"]
    if not sel:
        print("round: no Danbooru random labels to score", flush=True)
        return None
    return crops[sel], [items[i] for i in sel]


def _errors(pn, model, device, title, crops, items):
    """Per-item network rotation errors in degrees (report() prints the summary)."""
    if not items:
        return None
    rots, _ = pn.predict(model, crops, device)
    return pn.report(title, pn.matrix_to_angles_np(rots), items)


def score_models(names, libs, device=None):
    """Mean network (not fused) rotation error, degrees, of each model on the held-out unsure
    labels and the random labels, pooled over libs = [(name, data, labels, split)]; the
    numbers scored; per-library means; Danbooru random-queue means (information only, when
    Danbooru is not one of libs, None without crops)."""
    import torch
    from manneko.pose import pose_net as pn
    picked = {}   # (lib, key) -> (crops, items)
    for lib, data, labels, split in libs:
        rows = read_labels(labels)
        sets = _label_sets(rows, split, data)
        for which, key in (("heldout", "unsure"), ("random", "random")):
            crops, kept = label_crops(rows, sets[which], data)
            picked[lib, key] = (crops, [{"truth": [r["label"][a] for a in pn.AXES]} for r in kept])
    dan = _danbooru_random() if len(libs) == 1 and libs[0][0] != "Danbooru" else None
    device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    scores, per_lib, dan_scores = {}, {}, ({} if dan is not None else None)
    for name in names:
        print(f"{name}:", flush=True)
        model = pn.load_model(name, device)
        errs = {"unsure": [], "random": []}
        for (lib, key), (crops, items) in picked.items():
            geo = _errors(pn, model, device, f"{lib} {key}", crops, items)
            if geo is not None:
                errs[key].append(geo)
                per_lib.setdefault(name, {})[f"{lib} {key}"] = float(geo.mean())
        scores[name] = {k: (float(np.concatenate(v).mean()) if v else None) for k, v in errs.items()}
        if dan is not None:
            dan_scores[name] = float(_errors(pn, model, device, "Danbooru random", *dan).mean())
        del model
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
    n = {"heldout": sum(len(v[1]) for (_, k), v in picked.items() if k == "unsure"),
         "random": sum(len(v[1]) for (_, k), v in picked.items() if k == "random")}
    n["by_library"] = {f"{lib} {key}": len(v[1]) for (lib, key), v in picked.items()}
    if dan is not None:
        dan_scores["n"] = len(dan[1])
    return scores, n, dan_scores, per_lib


def base_checkpoint():
    """(name, path) of the model a round starts from: the promoted branch, else pose_net."""
    from manneko.pose import pose_net as pn
    hq = pn.OUT / f"{PROMOTED}.pt"
    return (PROMOTED, hq) if hq.exists() else ("pose_net", pn.OUT / "pose_net.pt")


def base_pseudo_axes(path):
    import torch
    args = torch.load(path, map_location="cpu", weights_only=False).get("args") or {}
    if not isinstance(args, dict):
        args = vars(args)
    return args.get("pseudo_axes") or "yr"


def _fmt(v):
    return "-" if v is None else f"{v:.3f}"


def calibrate(data=HQ, labels=HQ_LABELS, also=(), danbooru=None):
    """Fit a separate checkpoint from the existing round's train labels. Never promote it."""
    import torch
    from manneko.pose import pose_net as pn, yaw_calibration

    profile_name = "danbooru" if danbooru else "shared"
    profile = yaw_calibration.PROFILES[profile_name]
    libs, training, protect = [], [], []
    if danbooru:
        labels = Path(labels)
        split = load_split(labels / "split.json")
        if not split["assigned"]:
            raise SystemExit(f"Missing HQ split in {labels}. Run an HQ round first.")
        protect.append((data, labels, split, read_labels(labels)))
        targets = [("Danbooru", *danbooru)]
    else:
        targets = [("HQ", data, labels)]
        for d, l in also:
            name = Path(l).name
            targets.append(("Danbooru" if name == "labels" else name, d, l))
    for name, d, l in targets:
        d, l = Path(d), Path(l)
        split = load_split(l / "split.json")
        if not split["assigned"] or not (d / "crops/labels_index.json").exists():
            raise SystemExit(f"Missing split or indexed label crops for {l}. Run an HQ round first.")
        if any(lib[0] == name for lib in libs):
            raise SystemExit(f"Duplicate library name: {name}")
        libs.append((name, d, l, split))
        training.append((d, l, split, read_labels(l)))
    human = pn.pooled_human_train(training, protect=protect)
    if human is None:
        raise SystemExit("No eligible train labels for calibration")
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    checkpoint = torch.load(pn.OUT / f"{PROMOTED}.pt", map_location="cpu")
    if checkpoint.get("yaw_strength"):
        raise SystemExit("Start from an uncalibrated HQ checkpoint")
    model = pn.model_from_checkpoint(checkpoint, device)
    rotations, _ = pn.predict(model, human["crops"], device)
    strength = yaw_calibration.fit(rotations, human["rots"], human["weights"], profile)
    del model
    print(f"Yaw strength {strength:.3f} fitted on {len(rotations)} training faces", flush=True)
    checkpoint.update(yaw_strength=strength, yaw_profile=profile_name)
    dest = pn.OUT / f"{profile.checkpoint}.pt"
    tmp = dest.with_suffix(".pt.tmp")
    torch.save(checkpoint, tmp)
    tmp.replace(dest)
    del checkpoint
    print(f"Saved {dest}. The active checkpoint is unchanged.", flush=True)

    names = [PROMOTED, profile.checkpoint]
    shared = yaw_calibration.PROFILES["shared"].checkpoint
    if danbooru and (pn.OUT / f"{shared}.pt").is_file():
        names.insert(1, shared)
    scores, n, _, per_lib = score_models(names, libs, device)
    print("Mean rotation error in degrees: " + " -> ".join(names))
    for key, count in n["by_library"].items():
        print(f"{key} (n={count}): " + " -> ".join(_fmt(per_lib.get(name, {}).get(key)) for name in names))
    if len(libs) > 1:
        for key in ("unsure", "random"):
            print(f"Pooled {key}: " + " -> ".join(_fmt(scores[name][key]) for name in names))


def run_round(data=HQ, labels=HQ_LABELS, steps=2000, force_train=False, also=()):
    """One round: split new labels, cut crops, train a candidate from the current HQ
    model, score both, promote past the gate. Returns the round entry, or None when
    nothing was trained. also = more (data, labels) libraries whose labels are trained on
    and scored with the HQ ones, pooled (each keeps its own <labels>/split.json); a promoted
    model then predicts every library's angles."""
    import datetime
    from manneko.pose import pose_net as pn
    data, labels = Path(data).resolve(), Path(labels).resolve()
    libs = []
    for d, l in [(data, labels), *[(Path(d).resolve(), Path(l).resolve()) for d, l in also]]:
        name = "HQ" if l == labels else ("Danbooru" if l.name == "labels" else l.name)
        sp_path = l / "split.json"
        sp = load_split(sp_path)
        rows = read_labels(l)
        before = len(sp.get("assigned", {}))
        assign_splits(rows, label_hashes(rows, l, sp.get("assigned", {})), sp)
        if len(sp["assigned"]) != before:
            save_split(sp_path, sp)
        libs.append((name, d, l, sp))
    split_path, split = labels / "split.json", libs[0][3]
    per = {name: {k: len(v) for k, v in _label_sets(read_labels(l), sp, d).items()} for name, d, l, sp in libs}
    counts = {k: sum(c[k] for c in per.values()) for k in ("train", "heldout", "random")}
    for name, c in per.items():
        print(f"round: {name} labels train {c['train']}, held-out unsure {c['heldout']}, random {c['random']}",
              flush=True)
    if len(libs) > 1:
        print(f"round: pooled train {counts['train']}, held-out unsure {counts['heldout']}, "
              f"random {counts['random']}", flush=True)
    missing = []
    if not counts["train"]:
        missing.append("no train-split labels to learn from")
    if counts["heldout"] < MIN_UNSURE:
        missing.append(f"{MIN_UNSURE - counts['heldout']} more held-out unsure labels "
                       f"(need {MIN_UNSURE})")
    if counts["random"] < MIN_RANDOM:
        missing.append(f"{MIN_RANDOM - counts['random']} more random labels "
                       f"(need {MIN_RANDOM})")
    if missing:
        print("round: " + "; ".join(missing), flush=True)
        if not force_train:
            print("round: nothing trained (--force-train trains and reports anyway)", flush=True)
            return None
    for name, d, l, _ in libs:
        _run_step(f"pose_data labels ({name})", ["-m", "manneko.pose.pose_data", "labels",
                                                 "--data", d, "--labels", l], tag="round")
    base, base_path = base_checkpoint()
    if not base_path.exists():
        raise SystemExit(f"round: base checkpoint {base_path} missing")
    axes = base_pseudo_axes(base_path)
    print(f"round: base {base}, --pseudo-axes {axes}", flush=True)
    cand_path = pn.OUT / f"{CANDIDATE}.pt"
    # last round's candidate must not be scored if this train step saves nothing
    cand_path.unlink(missing_ok=True)
    extra = [x for _, d, l, _ in libs[1:] for x in ("--also-labels", f"{d}={l}")]
    _run_step("train candidate", [
        "-m", "manneko.pose.pose_net", "train", "--data", data, "--labels", labels,
        "--split", split_path, "--init", base_path, "--name", CANDIDATE,
        "--steps", steps, "--pseudo-axes", axes, *extra], tag="round")
    if not cand_path.exists():
        raise SystemExit(f"round: training left no {cand_path}")
    scores, n, dan, per_lib = score_models([base, CANDIDATE], [(name, d, l, sp) for name, d, l, sp in libs])
    cur, cand = scores[base], scores[CANDIDATE]
    promoted, reason = gate(cur, cand, n["heldout"], n["random"])
    # Pooled, one library's loss can hide behind another's gain: no library's random set (the
    # unbiased one) may get worse by more than the slack the pooled check allows.
    for key, before in sorted(per_lib.get(base, {}).items()):
        after = per_lib.get(CANDIDATE, {}).get(key)
        if promoted and len(libs) > 1 and key.endswith(" random") and after is not None \
                and after - before > RANDOM_SLACK:
            promoted, reason = False, f"{key} set worse by {after - before:.1f} deg"
    print(f"\nround: network rotation error, mean deg   {base:>14s}  candidate")
    for key in sorted(per_lib.get(base, {})):
        print(f"  {key:<26s}(n={n['by_library'][key]:3d})  {_fmt(per_lib[base][key]):>14s}  "
              f"{_fmt(per_lib.get(CANDIDATE, {}).get(key))}")
    print(f"  {'held-out unsure, pooled':<26s}(n={n['heldout']:3d})  {_fmt(cur['unsure']):>14s}  "
          f"{_fmt(cand['unsure'])}")
    print(f"  {'random, pooled':<26s}(n={n['random']:3d})  {_fmt(cur['random']):>14s}  "
          f"{_fmt(cand['random'])}")
    if dan is not None:
        print(f"  Danbooru random    (n={dan['n']:3d}, info)      {_fmt(dan[base]):>14s}  "
              f"{_fmt(dan[CANDIDATE])}")
    print(f"round: {'PROMOTED' if promoted else 'not promoted'}: {reason}", flush=True)
    entry = {"date": datetime.date.today().isoformat(),
             "counts": {"train": counts["train"], "heldout": n["heldout"], "random": n["random"]},
             "libraries": {name: str(l) for name, _, l, _ in libs},
             "scores": {"current": cur, "candidate": cand, "by_library": per_lib,
                        "danbooru_random": None if dan is None else {
                            "current": dan[base], "candidate": dan[CANDIDATE], "n": dan["n"]}},
             "base": base, "promoted": promoted, "reason": reason}
    if promoted:
        dest = pn.OUT / f"{PROMOTED}.pt"
        tmp = pn.OUT / f"{PROMOTED}.pt.tmp"
        shutil.copy2(cand_path, tmp)
        os.replace(tmp, dest)
        print(f"round: {cand_path.name} -> {dest}", flush=True)
    split.setdefault("rounds", []).append(entry)
    save_split(split_path, split)
    if promoted:
        for name, d, _, _ in libs:
            _run_step(f"pose_net predict ({name})", ["-m", "manneko.pose.pose_net", "predict",
                                                    "--data", d, "--name", PROMOTED], tag="round")
            _run_step(f"fuse_pose ({name})", ["-m", "manneko.pose.fuse_pose", "--data", d], tag="round")
    return entry


def train_quality(data: Path, labels: Path, also=()) -> None:
    """One quality model over every library given: embed each library's crops once (again only
    when its crops change), fit on all their ratings, write each library's predictions."""
    from argparse import Namespace
    from manneko.pipeline import quality_model as qm
    libs = [(Path(data), Path(labels))]
    for pair in also:
        d, sep, l = pair.partition("=")
        if not sep:
            raise SystemExit(f"--also wants DATA=LABELS, got {pair!r}")
        libs.append((Path(d), Path(l)))
    for d, l in libs:
        qm.configure(d, l)
        crops = qm.CROPS / "real.npy"
        if not crops.exists():
            raise SystemExit(f"{crops} is missing; measure that library first.")
        if not qm.EMBED.exists() or qm.EMBED.stat().st_mtime < crops.stat().st_mtime:
            print(f"== quality: embedding {d}", flush=True)
            qm.do_embed(Namespace(batch=64))
    qm.do_train(Namespace(write=True, libs=libs))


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
    p = sub.add_parser("import-twitter", help="link filtered Twitter likes in as a local library")
    p.add_argument("src", type=Path, help="folder of <tweet id>_<n>.jpg files")
    p.add_argument("--data", type=Path, default=TWITTER)
    p.set_defaults(fn=lambda a: import_twitter(a.src, a.data))
    p = sub.add_parser("tag", help="mark comic pages and collages (layout.csv)")
    p.add_argument("--data", type=Path, default=HQ)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--redo", action="store_true",
                   help="re-score every image and rewrite layout.csv (atomic replace)")
    p.set_defaults(fn=lambda a: tag(a.data, a.batch, a.redo))
    p = sub.add_parser("haruka", help="Haruka tags (foidfinder's model) for images not tagged yet")
    p.add_argument("--data", type=Path, default=HQ)
    p.add_argument("--limit", type=int, default=None)
    p.set_defaults(fn=lambda a: __import__("manneko.pipeline.haruka", fromlist=["x"]).tag_library(a.data, limit=a.limit))
    p = sub.add_parser("measure", help="layout tags, poses, crops, network, fusion")
    p.add_argument("--data", type=Path, default=HQ)
    p.add_argument("--net", default=None)
    p.set_defaults(fn=lambda a: measure(a.data, a.net or default_net()))
    p = sub.add_parser("quality", help="train the reference-quality model on the HQ ratings "
                                       "(Keep / Skip and 1-3); the Keep / skip queue then asks about faces near the 0.7 cut")
    p.add_argument("--data", type=Path, default=HQ)
    p.add_argument("--labels", type=Path, default=HQ_LABELS)
    p.add_argument("--also", action="append", default=[], metavar="DATA=LABELS",
                   help="another library to learn from and score (repeatable), e.g. "
                        "the Danbooru data folder and its labels folder")
    p.set_defaults(fn=lambda a: train_quality(a.data, a.labels, a.also))
    p = sub.add_parser("calibrate", help="fit and score a separate yaw-calibrated HQ checkpoint")
    p.add_argument("--data", type=Path, default=HQ)
    p.add_argument("--labels", type=Path, default=HQ_LABELS)
    target = p.add_mutually_exclusive_group()
    target.add_argument("--also", action="append", default=[], metavar="DATA=LABELS",
                        help="fit one shared calibration with the additional libraries")
    target.add_argument("--danbooru", metavar="DATA=LABELS",
                        help="fit only Danbooru, excluding near-duplicates of both libraries' holdouts")
    p.set_defaults(fn=lambda a: calibrate(a.data, a.labels, [x.split("=", 1) for x in a.also],
                                         a.danbooru.split("=", 1) if a.danbooru else None))
    p = sub.add_parser("round", help="fine-tune the branch on the HQ labels, promote it "
                                     "only if it beats the current HQ model on held-out labels")
    p.add_argument("--data", type=Path, default=HQ)
    p.add_argument("--labels", type=Path, default=HQ_LABELS)
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--force-train", action="store_true",
                   help="train and report even with too few labels to promote")
    p.add_argument("--also", action="append", default=[], metavar="DATA=LABELS",
                   help="another library to train on and score with the HQ labels, pooled (repeatable), "
                        "e.g. the Danbooru data folder and its labels folder")
    p.set_defaults(fn=lambda a: run_round(a.data, a.labels, a.steps, a.force_train,
                                          [tuple(x.split("=", 1)) for x in a.also]))
    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()

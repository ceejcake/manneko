"""Comic pages and collages: whole-image WD tagger scores plus a gutter-line detector.

`python -m manneko.pipeline.hq tag` writes <data>/layout.csv (one row per image id);
`excluded_ids(data)` is the one gate the review app and pose_net read. A library without
layout.csv (Danbooru) excludes nothing.
"""
from __future__ import annotations

import csv
import os
import time
from pathlib import Path

import cv2
import numpy as np

from manneko import ROOT

MODEL_DIR = ROOT / "models" / "wd-convnext-tagger-v3"
LAYOUT_TAGS = ("comic", "4koma", "2koma", "collage", "column_lineup", "split_screen")
# Photos of real people (osu! backgrounds of singers and bands). The tagger has no photo tag;
# "realistic" scored 0.39-0.95 on every close-up photo rated so far and under 0.1 on drawings.
PHOTO_TAGS = {"realistic": 0.3}
TAGS = LAYOUT_TAGS + ("upside-down", "sideways", *PHOTO_TAGS)   # upside-down, sideways: recorded only
TAG_THRESHOLD = 0.35
COLUMNS = ["id", *TAGS, "gutters_v", "gutters_h", "excluded"]
IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".webp"}
SIZE = 448

# Gutter detector
SPLIT_LO, SPLIT_HI = 0.05, 0.95   # a split line lies inside this share of the image
FLAT_TOL = 10                     # grey levels from the line's median
FLAT_SHARE = 0.95                 # share of a line's pixels within FLAT_TOL
MERGE_GAP = 3                     # flat lines this close (px) are one band
MAX_WIDTH = 0.06                  # a band wider than this share of the image is scenery
SIDE_GAP = 2                      # the sides of a band start this many px beyond it
SIDE_REACH = 0.015                # and reach this share of the image (at least 4 px) further
SIDE_DIFF = 20                    # levels (any colour channel) a side must differ from the band
SIDE_SHARE = 0.5                  # share of the band's length with content on both sides
SIDE_RATIO = 0.8                  # ... and of the length with content on either side
LINE_CLUSTER = 0.03               # lines closer than this share of the image count once
SPLIT_SHARE = 0.75                # one vertical line near the middle, with content on both
SPLIT_CENTRE = (0.4, 0.6)         # sides along this share of it, splits two panels


def _bands(grey: np.ndarray, colour: np.ndarray) -> list[dict]:
    """Candidate split bands between rows of `grey` (H x W float32; `colour` the same
    picture as H x W x 3, float): runs of flat rows, merged, away from the border margins.
    Each band: a, b (first and last row), both / either (share of its length where the
    picture leaves the band's colour on both sides / on at least one side), colour."""
    n = grey.shape[0]
    if n < 8:
        return []
    med = np.median(grey, axis=1, keepdims=True)
    flat = (np.abs(grey - med) <= FLAT_TOL).mean(axis=1) >= FLAT_SHARE
    idx = np.flatnonzero(flat)
    if not len(idx):
        return []
    breaks = np.flatnonzero(np.diff(idx) > MERGE_GAP + 1)
    reach = max(4, int(SIDE_REACH * n))
    out = []
    for a, b in zip(np.r_[idx[0], idx[breaks + 1]], np.r_[idx[breaks], idx[-1]]):
        if a <= MERGE_GAP or b >= n - 1 - MERGE_GAP:
            continue                             # part of a solid margin
        if b - a + 1 > MAX_WIDTH * n or not SPLIT_LO * n <= (a + b) / 2 <= SPLIT_HI * n:
            continue
        lo, hi = a - SIDE_GAP - reach, b + 1 + SIDE_GAP
        if lo < 0 or hi + reach > n:
            continue
        rows = flat[a:b + 1]
        band = np.median(colour[a:b + 1][rows], axis=0)
        # content: within reach of the band, the picture leaves the band's colour
        above = (np.abs(colour[lo:lo + reach] - band).max(axis=2) > SIDE_DIFF).any(axis=0)
        below = (np.abs(colour[hi:hi + reach] - band).max(axis=2) > SIDE_DIFF).any(axis=0)
        out.append({"a": int(a), "b": int(b), "both": float((above & below).mean()),
                    "either": float((above | below).mean()),
                    "colour": [float(v) for v in np.median(band, axis=0)]})
    return out


def _axis_lines(grey: np.ndarray, colour: np.ndarray) -> tuple[int, bool]:
    """Split lines between rows of `grey` (H x W float32): horizontal lines, and whether
    one of them splits the picture near the middle. A line is a flat band that parts two
    content regions along most of its length: the picture leaves the band's colour on
    both sides, not just on one (a flat strip of a flat background)."""
    centres, split = [], False
    for band in _bands(grey, colour):
        if band["both"] < SIDE_SHARE or band["both"] < SIDE_RATIO * band["either"]:
            continue
        centre = (band["a"] + band["b"]) / 2 / grey.shape[0]
        centres.append(centre)
        split |= band["both"] >= SPLIT_SHARE and SPLIT_CENTRE[0] <= centre <= SPLIT_CENTRE[1]
    count, last = 0, None
    for c in sorted(centres):
        if last is None or c - last > LINE_CLUSTER:
            count += 1
        last = c
    return count, split


def gutter_counts(img: np.ndarray) -> tuple[int, int, bool]:
    """(vertical lines, horizontal lines, a vertical line splits the picture in two)."""
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    grey = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    colour = img.astype(np.float32)
    v, split = _axis_lines(np.ascontiguousarray(grey.T), np.ascontiguousarray(colour.transpose(1, 0, 2)))
    h, _ = _axis_lines(grey, colour)
    return v, h, split


def gutter_lines(img: np.ndarray) -> tuple[int, int]:
    """(vertical, horizontal) internal split lines: panel gutters, flat bands with
    picture content on both sides."""
    return gutter_counts(img)[:2]


def is_excluded(tags: dict, gutters: tuple[int, int], split: bool = False) -> str:
    """Why the image is a comic page, collage or photo ("" when it is kept). Gutters exclude at
    2 lines on one axis, 1 on each, or one vertical line splitting two side-by-side
    panels (`split`; a lone horizontal line is more often a horizon)."""
    hot = [(tags.get(t, 0.0), t) for t in LAYOUT_TAGS if tags.get(t, 0.0) >= TAG_THRESHOLD]
    if hot:
        score, tag = max(hot)
        return f"{tag} {score:.2f}"
    for tag, limit in PHOTO_TAGS.items():
        if tags.get(tag, 0.0) >= limit:
            return f"photo ({tag} {tags[tag]:.2f})"
    v, h = gutters
    if v >= 2 or h >= 2 or (v >= 1 and h >= 1):
        return f"gutters {v}v {h}h"
    if split and v:
        return "gutters split"
    return ""


def read_image(path: Path):
    """BGR image, or None when it cannot be decoded (Unicode-safe)."""
    try:
        return cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    except (OSError, ValueError):
        return None


def prepare(img: np.ndarray) -> np.ndarray:
    """Tagger input: padded white to a square, 448 x 448, BGR, scaled to [-1, 1], CHW."""
    h, w = img.shape[:2]
    s = max(h, w)
    sq = np.full((s, s, 3), 255, np.uint8)
    y, x = (s - h) // 2, (s - w) // 2
    sq[y:y + h, x:x + w] = img
    sq = cv2.resize(sq, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    return ((sq.astype(np.float32) / 255 - 0.5) / 0.5).transpose(2, 0, 1)


class Tagger:
    """WD convnext tagger v3, scores for TAGS only."""

    def __init__(self, model_dir: Path | None = None, device: str | None = None):
        model_dir = Path(model_dir or MODEL_DIR)
        weights, names = model_dir / "model.safetensors", model_dir / "selected_tags.csv"
        for p in (weights, names):
            if not p.exists():
                raise SystemExit(f"tagger model missing: {p}")
        import timm
        import torch
        from safetensors.torch import load_file
        with open(names, encoding="utf-8") as fh:
            all_names = [r["name"] for r in csv.DictReader(fh)]
        self.index = [all_names.index(t) for t in TAGS]
        model = timm.create_model("convnext_base", pretrained=False, num_classes=10861,
                                  act_layer="gelu_tanh")
        model.load_state_dict(load_file(str(weights)))
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.half = self.device.startswith("cuda")
        model = model.eval().to(self.device)
        self.model = model.half() if self.half else model
        self.torch = torch

    def __call__(self, images: list[np.ndarray]) -> list[dict]:
        torch = self.torch
        x = torch.from_numpy(np.stack([prepare(i) for i in images])).to(self.device)
        if self.half:
            x = x.half()
        with torch.no_grad():
            p = torch.sigmoid(self.model(x).float())[:, self.index].cpu().numpy()
        return [{t: float(v) for t, v in zip(TAGS, row)} for row in p]


def _read_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def haruka_decision(row: dict, haruka_row: dict) -> str:
    """The exclusion for one layout.csv row with the comic/collage tags taken from Haruka
    (tags_haruka.csv) instead of WD. The photo rule keeps WD's `realistic` from layout.csv:
    Haruka gives realistic-style paintings high `realistic` too (2026-12 comparison on
    4,000 HQ images), and those are drawings to keep. Gutter counts come from layout.csv."""
    def num(row, t):
        try:
            return float(row.get(t) or 0.0)
        except ValueError:
            return 0.0
    tags = {t: num(haruka_row, t) for t in LAYOUT_TAGS}
    tags.update({t: num(row, t) for t in PHOTO_TAGS})
    try:
        gutters = (int(row.get("gutters_v") or 0), int(row.get("gutters_h") or 0))
    except ValueError:
        gutters = (0, 0)
    return is_excluded(tags, gutters, split=(row.get("excluded") or "").strip() == "gutters split")


def decisions(data: Path) -> dict[int, str]:
    """Image id -> why it is excluded ("" when kept), for every image in <data>/layout.csv.
    Where <data>/tags_haruka.csv has the image, Haruka's tags decide (they take priority
    over the WD tags layout.csv stored); otherwise layout.csv's own verdict stands."""
    from manneko.pipeline.haruka import read_tags
    haruka = read_tags(data)
    out = {}
    for r in _read_rows(Path(data) / "layout.csv"):
        if not (r.get("id") or "").isdigit():
            continue
        i = int(r["id"])
        out[i] = haruka_decision(r, haruka[i]) if i in haruka else (r.get("excluded") or "").strip()
    return out


def excluded_ids(data: Path) -> set[int]:
    """Image ids that are comic pages, collages or photos (empty without layout.csv)."""
    return {i for i, why in decisions(data).items() if why}


def tag_library(data: Path, batch: int = 16, redo: bool = False) -> dict:
    """Tag the images of <data>/images not yet in <data>/layout.csv, appending rows as it
    goes. With redo, score every image into a temporary file that replaces layout.csv
    once complete (an interrupted redo leaves the old file). Returns counts: tagged,
    excluded (of those tagged), skipped (already in layout.csv), unreadable."""
    data = Path(data)
    path = data / "layout.csv"
    if not redo and path.exists() and path.stat().st_size:
        with open(path, encoding="utf-8") as fh:
            header = next(csv.reader(fh), [])
        if header != COLUMNS:
            raise SystemExit(f"tag: {path} has columns {header}, expected {COLUMNS} "
                             "(hq tag --redo rewrites it)")
    done = set() if redo else {r["id"] for r in _read_rows(path)}
    image_dir = data / "images"
    images = sorted((p for p in image_dir.iterdir()
                     if p.suffix.lower() in IMAGE_TYPES and p.stem.isdigit()),
                    key=lambda p: int(p.stem)) if image_dir.exists() else []
    todo = [p for p in images if str(int(p.stem)) not in done]
    counts = {"tagged": 0, "excluded": 0, "skipped": len(images) - len(todo), "unreadable": 0}
    print(f"tag: {len(todo)} images to tag, {counts['skipped']} already in {path.name}", flush=True)
    if not todo:
        return counts
    tagger = Tagger()
    out = path.with_name(path.name + ".tmp") if redo else path
    new = redo or not path.exists() or not path.stat().st_size
    start, last = time.time(), time.time()
    with open(out, "w" if redo else "a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=COLUMNS)
        if new:
            writer.writeheader()
        for i in range(0, len(todo), batch):
            chunk = []
            for p in todo[i:i + batch]:
                img = read_image(p)
                if img is None:
                    counts["unreadable"] += 1
                    print(f"tag: cannot read {p.name}", flush=True)
                else:
                    chunk.append((p, img))
            if not chunk:
                continue
            for (p, img), scores in zip(chunk, tagger([img for _, img in chunk])):
                v, h, split = gutter_counts(img)
                reason = is_excluded(scores, (v, h), split)
                writer.writerow({"id": int(p.stem), **{t: f"{scores[t]:.3f}" for t in TAGS},
                                 "gutters_v": v, "gutters_h": h, "excluded": reason})
                counts["tagged"] += 1
                counts["excluded"] += bool(reason)
            fh.flush()
            if time.time() - last > 10 or i + batch >= len(todo):
                last = time.time()
                print(f"tag: {counts['tagged'] + counts['unreadable']}/{len(todo)} "
                      f"({counts['excluded']} excluded, {last - start:.0f}s)", flush=True)
    if redo:
        os.replace(out, path)
        print(f"tag: rewrote {path}", flush=True)
    return counts

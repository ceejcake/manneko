"""Comic pages and collages: whole-image WD tagger scores plus a gutter-line detector.

`python -m manneko.pipeline.hq tag` writes <data>/layout.csv (one row per image id);
`excluded_ids(data)` is the one gate the review app and pose_net read. A library without
layout.csv (Danbooru) excludes nothing.
"""
from __future__ import annotations

import csv
import time
from pathlib import Path

import cv2
import numpy as np

from manneko import ROOT

MODEL_DIR = ROOT / "models" / "wd-convnext-tagger-v3"
LAYOUT_TAGS = ("comic", "4koma", "2koma", "collage", "column_lineup", "split_screen")
TAGS = LAYOUT_TAGS + ("upside-down", "sideways")       # the last two are recorded only
TAG_THRESHOLD = 0.35
COLUMNS = ["id", *TAGS, "gutters_v", "gutters_h", "excluded"]
IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".webp"}
SIZE = 448

# Gutter detector
SPLIT_LO, SPLIT_HI = 0.05, 0.95   # a split line lies inside this share of the image
FLAT_TOL = 10                     # grey levels from the line's median
FLAT_SHARE = 0.95                 # share of a line's pixels within FLAT_TOL
EDGE_DIFF = 24                    # grey step across a straight edge, per pixel
EDGE_SHARE = 0.95                 # share of the line that steps by EDGE_DIFF
MERGE_GAP = 3                     # lines this close (px) are one line
MAX_WIDTH = 0.06                  # a split band wider than this share of the image is scenery


def _axis_lines(grey: np.ndarray) -> int:
    """Split lines between rows of `grey` (H x W float32): horizontal lines."""
    n = grey.shape[0]
    if n < 8:
        return 0
    med = np.median(grey, axis=1, keepdims=True)
    flat = (np.abs(grey - med) <= FLAT_TOL).mean(axis=1) >= FLAT_SHARE
    pairs = grey[:-1] + grey[1:]                 # pairs[k] = rows k, k+1
    step = np.abs(pairs[:-2] - pairs[2:]) / 2    # rows k, k+1 against rows k+2, k+3
    edge = np.zeros(n, bool)
    edge[2:n - 1] = (step >= EDGE_DIFF).mean(axis=1) >= EDGE_SHARE
    line = flat | edge
    idx = np.flatnonzero(line)
    if not len(idx):
        return 0
    breaks = np.flatnonzero(np.diff(idx) > MERGE_GAP + 1)
    starts = np.r_[idx[0], idx[breaks + 1]]
    ends = np.r_[idx[breaks], idx[-1]]
    count = 0
    for a, b in zip(starts, ends):
        if a <= MERGE_GAP or b >= n - 1 - MERGE_GAP:
            continue                             # part of a solid margin
        if b - a + 1 > MAX_WIDTH * n:
            continue
        if SPLIT_LO * n <= (a + b) / 2 <= SPLIT_HI * n:
            count += 1
    return count


def gutter_lines(img: np.ndarray) -> tuple[int, int]:
    """(vertical, horizontal) internal split lines: panel gutters, or straight panel
    edges that cross the whole picture."""
    grey = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    grey = grey.astype(np.float32)
    return _axis_lines(np.ascontiguousarray(grey.T)), _axis_lines(grey)


def is_excluded(tags: dict, gutters: tuple[int, int]) -> str:
    """Why the image is a comic page or collage ("" when it is kept)."""
    hot = [(tags.get(t, 0.0), t) for t in LAYOUT_TAGS if tags.get(t, 0.0) >= TAG_THRESHOLD]
    if hot:
        score, tag = max(hot)
        return f"{tag} {score:.2f}"
    v, h = gutters
    if v >= 2 or h >= 2 or (v >= 1 and h >= 1):
        return f"gutters {v}v {h}h"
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


def excluded_ids(data: Path) -> set[int]:
    """Image ids <data>/layout.csv marks as comic pages or collages (empty without the file)."""
    out = set()
    for r in _read_rows(Path(data) / "layout.csv"):
        if (r.get("excluded") or "").strip() and (r.get("id") or "").isdigit():
            out.add(int(r["id"]))
    return out


def tag_library(data: Path, batch: int = 16) -> dict:
    """Tag the images of <data>/images not yet in <data>/layout.csv, appending rows as it
    goes. Returns counts: tagged, excluded (of those tagged), skipped (already in
    layout.csv), unreadable."""
    data = Path(data)
    path = data / "layout.csv"
    if path.exists() and path.stat().st_size:
        with open(path, encoding="utf-8") as fh:
            header = next(csv.reader(fh), [])
        if header != COLUMNS:
            raise SystemExit(f"tag: {path} has columns {header}, expected {COLUMNS}")
    done = {r["id"] for r in _read_rows(path)}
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
    new = not path.exists() or not path.stat().st_size
    start, last = time.time(), time.time()
    with open(path, "a", newline="", encoding="utf-8") as fh:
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
                v, h = gutter_lines(img)
                reason = is_excluded(scores, (v, h))
                writer.writerow({"id": int(p.stem), **{t: f"{scores[t]:.3f}" for t in TAGS},
                                 "gutters_v": v, "gutters_h": h, "excluded": reason})
                counts["tagged"] += 1
                counts["excluded"] += bool(reason)
            fh.flush()
            if time.time() - last > 10 or i + batch >= len(todo):
                last = time.time()
                print(f"tag: {counts['tagged'] + counts['unreadable']}/{len(todo)} "
                      f"({counts['excluded']} excluded, {last - start:.0f}s)", flush=True)
    return counts

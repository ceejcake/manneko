"""High-quality library helpers (pixiv + osu! backgrounds): dHash, osu! parsing, held-out split."""
import json
import os
import re
import tempfile
from pathlib import Path

import cv2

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

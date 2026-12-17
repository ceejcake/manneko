"""Blind repeat labels: how consistently one person judges the same head pose.

A repeat is a second label for an evaluation face (random queue or held-out split), made
without seeing the first label or any model pose. Repeats are appended to
<labels>/repeats.jsonl, so labels.jsonl and every first label stay as they were.

The training page serves them as its "Blind repeat" queue (train_page.py), in the same
format as every other pose correction; eval_repeats.py scores them.
"""

from __future__ import annotations

import json
import random
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from manneko.pipeline import hq
from manneko.pose import estimate_pose as ep

AXES = ("yaw", "pitch", "roll")
SETS = ("random", "difficult")   # difficult = the held-out unsure queue
PER_GROUP = 8                    # faces per (origin, set): 6 groups give 48 with Pixiv, osu! and Danbooru
SEED = 1217
FILE = "repeats.jsonl"
_write_lock = threading.Lock()


@dataclass(frozen=True)
class Library:
    name: str
    data: Path
    labels: Path


def valid_angles(angles) -> bool:
    return (isinstance(angles, dict)
            and all(type(angles.get(k)) in (int, float) and np.isfinite(angles[k]) for k in AXES)
            and abs(angles["yaw"]) <= 180 and abs(angles["pitch"]) <= 90 and abs(angles["roll"]) <= 180)


def rotation(angles) -> np.ndarray:
    return np.asarray(ep.angles_to_rotation(*(float(angles[k]) for k in AXES)), dtype=np.float64)


def rotation_error(a, b) -> float:
    """Shortest 3D rotation between two poses in degrees: the metric of eval_views."""
    trace = np.trace(rotation(a).T @ rotation(b))
    return float(np.degrees(np.arccos(np.clip((trace - 1) / 2, -1, 1))))


def axis_gaps(a, b) -> dict:
    """Absolute per-angle differences in degrees, wrapped."""
    return {k: abs((float(a[k]) - float(b[k]) + 180) % 360 - 180) for k in AXES}


def start_roll(first: dict) -> float | None:
    """The roll a repeat may start from: the roll of the estimate the first label started on.
    Roll is the one angle a label hardly ever changes, so the picture can stand upright
    without giving away the yaw and pitch that the repeat is about."""
    predicted = first.get("predicted")
    return round(float(predicted["roll"]), 1) if valid_angles(predicted) else None


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            continue
    return out


def first_labels(lib: Library) -> dict[str, dict]:
    """Evaluation faces of one library: {source key: face}, the latest label per key.

    The random set is every random-queue label; the difficult set is every other label
    whose image the split holds out. Faces whose saved label image is gone are left out,
    because the repeat is made on that same image.
    """
    assigned = hq.load_split(lib.labels / "split.json").get("assigned", {})
    origins = hq.source_index(lib.data)
    latest = {}
    for row in read_jsonl(lib.labels / "labels.jsonl"):
        key = (row.get("source") or {}).get("key")
        if key:
            latest[key] = row
    faces = {}
    for key, row in latest.items():
        source = row["source"]
        if source.get("mode") == "random":
            which = "random"
        elif (assigned.get(row.get("sha1")) or {}).get("split") == "heldout":
            which = "difficult"
        else:
            continue
        box = row.get("bbox")
        if (not valid_angles(row.get("label")) or not isinstance(box, list) or len(box) != 4
                or not row.get("image") or not (lib.labels / row["image"]).is_file()):
            continue
        stem = Path(row.get("filename") or "").stem
        faces[key] = {
            "library": lib.name, "key": key, "set": which,
            # A library without sources.csv is the Danbooru one (hq.source_index).
            "origin": origins.get(stem) or origins.get(str(source.get("id"))) or "danbooru",
            "row": row,
        }
    return faces


def latest_repeats(lib: Library) -> dict[str, dict]:
    """{source key: its newest repeat}; a later row replaces an earlier one."""
    return {r["key"]: r for r in read_jsonl(lib.labels / FILE) if r.get("key")}


def plan(libraries, per_group=PER_GROUP, seed=SEED):
    """(faces still to repeat in a fixed shuffled order, progress counts).

    Every (origin, set) group gets the same quota, so the difficult and small groups are
    not drowned out by Danbooru's random labels. Faces already repeated count toward their
    group's quota, which keeps the selection stable while the work is in progress.
    """
    groups, done = {}, {}
    for lib in libraries:
        repeated = latest_repeats(lib)
        for key, face in first_labels(lib).items():
            group = face["origin"], face["set"]
            groups.setdefault(group, []).append(face)
            if key in repeated:
                done.setdefault(group, []).append(repeated[key])
    todo, target = [], 0
    for group in sorted(groups):
        faces = sorted(groups[group], key=lambda f: (f["library"], f["key"]))
        random.Random(f"{seed}:{group}").shuffle(faces)
        quota = min(per_group, len(faces))
        target += quota
        finished = {(r.get("library"), r["key"]) for r in done.get(group, [])}
        left = [f for f in faces if (f["library"], f["key"]) not in finished]
        todo.extend(left[:max(0, quota - len(finished))])
    random.Random(seed).shuffle(todo)
    saved = [r for rows in done.values() for r in rows]
    stats = {"target": target, "saved": len(saved),
             "cannot_tell": sum(1 for r in saved if r.get("cannot_tell"))}
    return todo, stats


def save(lib: Library, payload: dict) -> dict:
    """Append one repeat. Returns what was hidden while labeling: the first label and how
    far the repeat is from it."""
    key = payload.get("key")
    face = first_labels(lib).get(key) if isinstance(key, str) else None
    if face is None:
        raise ValueError("This face is not an evaluation label of that library.")
    first = face["row"]
    cannot_tell = payload.get("cannot_tell") is True
    label = None if cannot_tell else payload.get("label")
    if not cannot_tell and not valid_angles(label):
        raise ValueError("Check the three angles before saving.")
    confidence = payload.get("human_confidence")
    if confidence is not None and (type(confidence) is not int or not 1 <= confidence <= 10):
        raise ValueError("Angle confidence must be a whole number from 1 to 10.")
    # "roll": the picture stood upright from the estimated roll and the head faced front, so
    # only yaw and pitch were judged from nothing. "frontal": nothing was given at all.
    roll = start_roll(first) if payload.get("start") == "roll" else None
    record = {
        "library": lib.name, "key": key, "set": face["set"], "origin": face["origin"],
        "sha1": first.get("sha1"), "image": first["image"], "filename": first.get("filename"),
        "face": first.get("face"), "bbox": first["bbox"],
        # Which first label this repeats: a later re-review of the face must not pair with it.
        "first_saved_ns": first.get("saved_ns"), "first_label": first["label"],
        # The estimate the first label started from, to measure how far it pulled that label.
        "first_predicted": first.get("predicted"), "first_confidence": first.get("human_confidence"),
        "label": label, "cannot_tell": cannot_tell, "human_confidence": confidence,
        "note": str(payload.get("note") or ""),
        # How far the picture was turned on screen while labeling (degrees clockwise).
        "view": payload.get("view") or 0, "tool": str(payload.get("tool") or ""),
        "start": "frontal" if roll is None else "roll", "start_roll": roll, "saved_ns": time.time_ns(),
    }
    path = lib.labels / FILE
    with _write_lock:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    out = {"first": {"label": first["label"], "human_confidence": first.get("human_confidence")}}
    if label:
        out["difference"] = round(rotation_error(first["label"], label), 1)
    return out


def pairs(lib: Library) -> tuple[list[dict], list[dict]]:
    """(first/repeat pairs to score, repeats answered "cannot tell").

    A repeat pairs with the first label it was made against (first_label in its own row),
    even when the face was reviewed again later.
    """
    scored, unsure = [], []
    for repeat in latest_repeats(lib).values():
        if repeat.get("cannot_tell") or not valid_angles(repeat.get("label")):
            unsure.append(repeat)
        elif valid_angles(repeat.get("first_label")):
            scored.append(repeat)
    return scored, unsure

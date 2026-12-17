"""Image-based head pose network: a second opinion next to the landmark solver.

The landmark solver (estimate_pose.py) breaks down where landmarks do: side views, strong
tilts, unusual proportions. This network looks at the whole head crop instead. It starts
from an anime-pretrained ConvNeXt (SmilingWolf/wd-convnext-tagger-v3, Apache-2.0) and is
trained on three kinds of supervision:

  synthetic   rendered 3D heads with exact angles (render_synth.py)          -> exact loss
  pseudo      real drawings where the landmark solver is confident, |yaw|<60 -> capped loss
  tags        real drawings tagged "profile" on Danbooru                     -> must face sideways

With --split the HQ branch also trains on human corrections from the training partition
of each included library. Random and held-out labels remain evaluation data.

    python -m manneko.pose.pose_net train --steps 6000
    python -m manneko.pose.pose_net eval
    python -m manneko.pose.pose_net predict        # every library crop -> data/pose_net/library.npz

Needs the crops from pose_data.py and the GPU environment (.venv-gpu).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import threading
import queue
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from manneko.pose import estimate_pose as ep
from manneko.pose import yaw_calibration
from manneko import ROOT

DATA = ROOT / "data"
SYNTH_DATA = ROOT / "data"      # synthetic renders always live here, even when DATA is data_hq
LABELS = ROOT / "labels"
BACKBONE = ROOT / "models/wd-convnext-tagger-v3/model.safetensors"
OUT = ROOT / "models/pose_net"
HOLDOUT_MODELS = ("AvatarSample_C", "Sendagaya_Shino")
VIEW = 224            # network input
NOMINAL = 224 / 256   # share of the stored 256 crop the network sees by default
AXES = ("yaw", "pitch", "roll")


# ---------------------------------------------------------------------------
# Rotations
# ---------------------------------------------------------------------------

def rot6d_to_matrix(x: torch.Tensor) -> torch.Tensor:
    a, b = x[:, :3], x[:, 3:]
    c0 = F.normalize(a, dim=1)
    c1 = F.normalize(b - (c0 * b).sum(1, keepdim=True) * c0, dim=1)
    c2 = torch.cross(c0, c1, dim=1)
    return torch.stack([c0, c1, c2], dim=2)


def geodesic(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Angle in radians between batches of rotation matrices."""
    m = torch.bmm(a.transpose(1, 2), b)
    cos = ((m[:, 0, 0] + m[:, 1, 1] + m[:, 2, 2]) - 1) / 2
    return torch.acos(cos.clamp(-1 + 1e-6, 1 - 1e-6))


def angles_to_matrix_np(ang: np.ndarray) -> np.ndarray:
    return np.array([ep.angles_to_rotation(*a) for a in ang], dtype=np.float32)


def matrix_to_angles_np(r: np.ndarray) -> np.ndarray:
    return np.array([ep.rotation_to_angles(m) for m in r], dtype=np.float32)


def roll_matrix(theta: torch.Tensor) -> torch.Tensor:
    """Rotation for turning the picture clockwise by theta radians (the solver's +roll)."""
    c, s, z, o = torch.cos(theta), torch.sin(theta), torch.zeros_like(theta), torch.ones_like(theta)
    return torch.stack([torch.stack([c, -s, z], 1), torch.stack([s, c, z], 1), torch.stack([z, z, o], 1)], 1)


FLIP = torch.diag(torch.tensor([-1.0, 1.0, 1.0]))


def yaw_of(r: torch.Tensor) -> torch.Tensor:
    return -torch.atan2(r[:, 0, 2], r[:, 2, 2])


def roll_of(r: torch.Tensor) -> torch.Tensor:
    return torch.atan2(r[:, 1, 0], r[:, 1, 1])


def wrap_rad(d: torch.Tensor) -> torch.Tensor:
    return torch.atan2(torch.sin(d), torch.cos(d))


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class PoseNet(nn.Module):
    def __init__(self, pretrained: bool = True, frozen: int = 2):
        super().__init__()
        self.frozen = frozen
        import timm
        self.backbone = timm.create_model("convnext_base", pretrained=False, num_classes=0, act_layer="gelu_tanh")
        if pretrained:
            from safetensors.torch import load_file
            state = {k: v for k, v in load_file(str(BACKBONE)).items() if not k.startswith("head.fc")}
            missing, unexpected = self.backbone.load_state_dict(state, strict=False)
            assert not [k for k in missing if not k.startswith("head")], missing[:5]
        self.head = nn.Sequential(nn.Dropout(0.1), nn.Linear(self.backbone.num_features, 6))
        nn.init.normal_(self.head[1].weight, std=0.01)
        with torch.no_grad():
            self.head[1].bias.copy_(torch.tensor([1.0, 0, 0, 0, 1.0, 0]))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # The stem and first two stages stay as the tagger learned them: early drawing
        # features transfer as they are, and skipping their gradients halves the memory.
        b = self.backbone
        with torch.no_grad():
            x = b.stem(x)
            for stage in b.stages[:self.frozen]:
                x = stage(x)
        for stage in b.stages[self.frozen:]:
            x = stage(x)
        x = b.forward_head(b.norm_pre(x))
        return rot6d_to_matrix(self.head(x).float())


def normalise(x: torch.Tensor) -> torch.Tensor:
    """uint8-range BGR float (N,3,H,W) -> the tagger's input scaling."""
    return (x / 255.0 - 0.5) / 0.5


# ---------------------------------------------------------------------------
# GPU augmentation
# ---------------------------------------------------------------------------

def view_grid(n: int, device, theta=None, scale=None, shift=None, flip=None) -> torch.Tensor:
    """Sampling grid for a VIEW x VIEW window of the stored crop.

    theta > 0 turns the picture content clockwise on screen; scale is the share of the
    stored crop's side that the window covers; shift is the window centre in [-1, 1] units.
    """
    theta = torch.zeros(n, device=device) if theta is None else theta
    scale = torch.full((n,), NOMINAL, device=device) if scale is None else scale
    shift = torch.zeros(n, 2, device=device) if shift is None else shift
    sx = scale * (1 - 2 * flip.float()) if flip is not None else scale
    c, s = torch.cos(theta), torch.sin(theta)
    # The grid maps output to input, so undo the turn first, then the mirror.
    # Mirroring negates the entire x row of the linear transform.
    mat = torch.stack([torch.stack([sx * c, sx * s, shift[:, 0]], 1),
                       torch.stack([-scale * s, scale * c, shift[:, 1]], 1)], 1)
    return F.affine_grid(mat, (n, 3, VIEW, VIEW), align_corners=False)


def colour_jitter(x: torch.Tensor, strength: float = 1.0) -> torch.Tensor:
    n, dev = x.shape[0], x.device
    r = lambda lo, hi: torch.empty(n, 1, 1, 1, device=dev).uniform_(lo, hi)  # noqa: E731
    grey = x.mean(1, keepdim=True)
    x = grey + (x - grey) * r(1 - 0.6 * strength, 1 + 0.4 * strength)          # saturation
    x = (x - 127.5) * r(1 - 0.3 * strength, 1 + 0.3 * strength) + 127.5        # contrast
    x = x + r(-30 * strength, 30 * strength)                                   # brightness
    x = x * torch.empty(n, 3, 1, 1, device=dev).uniform_(1 - 0.15 * strength, 1 + 0.15 * strength)  # tint
    mono = (torch.rand(n, 1, 1, 1, device=dev) < 0.12).float()
    x = mono * x.mean(1, keepdim=True).expand_as(x) + (1 - mono) * x
    return x.clamp(0, 255)


def sketch(x: torch.Tensor) -> torch.Tensor:
    """Crude line-art look: dark where the picture has edges, white elsewhere."""
    g = x.mean(1, keepdim=True)
    dx = F.pad(g[:, :, :, 1:] - g[:, :, :, :-1], (0, 1, 0, 0))
    dy = F.pad(g[:, :, 1:, :] - g[:, :, :-1, :], (0, 0, 0, 1))
    edge = (dx.abs() + dy.abs()) * torch.empty(x.shape[0], 1, 1, 1, device=x.device).uniform_(3, 8)
    return (255 - edge).clamp(0, 255).expand_as(x)


def backgrounds(n: int, device, real: torch.Tensor | None) -> torch.Tensor:
    """Random backdrops for synthetic figures: flat colours, gradients, blurred drawings."""
    base = torch.rand(n, 3, 1, 1, device=device) * 255
    light = (torch.rand(n, 1, 1, 1, device=device) < 0.4).float()
    base = light * (200 + 55 * torch.rand(n, 3, 1, 1, device=device)) + (1 - light) * base
    bg = base.expand(n, 3, VIEW, VIEW).clone()
    ramp = torch.linspace(0, 1, VIEW, device=device).view(1, 1, VIEW, 1)
    other = torch.rand(n, 3, 1, 1, device=device) * 255
    grad = (torch.rand(n, 1, 1, 1, device=device) < 0.3).float()
    bg = grad * (base * (1 - ramp) + other * ramp) + (1 - grad) * bg
    if real is not None and len(real) >= n:
        blur = F.interpolate(F.interpolate(real[:n], size=10, mode="area"), size=VIEW, mode="bilinear")
        use = (torch.rand(n, 1, 1, 1, device=device) < 0.35).float()
        bg = use * blur + (1 - use) * bg
    return bg


def augment(crops: torch.Tensor, rots: torch.Tensor, train: bool, bg_source: torch.Tensor | None = None,
            max_roll: float = 30.0):
    """uint8 crops (N,256,256,C in BGR[A]) + rotations -> network input and adjusted rotations."""
    n, dev = crops.shape[0], crops.device
    x = crops.permute(0, 3, 1, 2).float()
    if train:
        theta = (torch.randn(n, device=dev) * math.radians(max_roll / 2)).clamp(-math.radians(max_roll),
                                                                               math.radians(max_roll))
        scale = torch.empty(n, device=dev).uniform_(0.74, 1.0)
        shift = torch.empty(n, 2, device=dev).uniform_(-0.07, 0.07)
        flip = torch.rand(n, device=dev) < 0.5
        grid = view_grid(n, dev, theta, scale, shift, flip)
    else:
        theta, flip = torch.zeros(n, device=dev), torch.zeros(n, dtype=torch.bool, device=dev)
        grid = view_grid(n, dev)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros" if x.shape[1] == 4 else "border",
                      align_corners=False)
    if x.shape[1] == 4:
        alpha = x[:, 3:] / 255.0
        x = x[:, :3] * alpha + backgrounds(n, dev, bg_source) * (1 - alpha)
    if train:
        x = colour_jitter(x)
        line = torch.rand(n, 1, 1, 1, device=dev) < 0.06
        x = torch.where(line, sketch(x), x)
        soft = torch.rand(n, device=dev) < 0.2
        if soft.any():
            k = int(torch.randint(2, 4, (1,)))
            x[soft] = F.interpolate(F.avg_pool2d(x[soft], k), size=VIEW, mode="bilinear")
        x = (x + torch.randn_like(x) * torch.empty(n, 1, 1, 1, device=dev).uniform_(0, 6)).clamp(0, 255)
    # Mirror first (S R S), then turn the picture (Rz R): the grid flips before it rotates.
    fl = FLIP.to(dev)
    rots = torch.where(flip.view(-1, 1, 1), fl @ rots @ fl, rots)
    rots = torch.bmm(roll_matrix(theta), rots)
    return normalise(x), rots


def self_test() -> None:
    """The augmentation must turn pictures and labels the same way."""
    img = torch.zeros(1, 256, 256, 3)
    img[0, 124:132, 190:198] = 255          # a dot to the right of centre
    theta = torch.tensor([math.radians(30.0)])
    grid = view_grid(1, "cpu", theta)
    out = F.grid_sample(img.permute(0, 3, 1, 2), grid, align_corners=False)[0, 0]
    ys, xs = torch.nonzero(out > 100, as_tuple=True)
    assert ys.float().mean() > VIEW / 2 + 10 and xs.float().mean() > VIEW / 2, "theta > 0 must turn content clockwise"
    r = torch.tensor(ep.angles_to_rotation(20, 10, 5), dtype=torch.float32)[None]
    got = ep.rotation_to_angles(torch.bmm(roll_matrix(theta), r)[0].numpy())
    want = ep.rotation_to_angles(ep.angles_to_rotation(0, 0, 30) @ ep.angles_to_rotation(20, 10, 5))
    assert np.allclose(got, want, atol=1e-3)
    mirrored = ep.rotation_to_angles((FLIP @ r[0] @ FLIP).numpy())
    assert np.allclose(mirrored, (-20, 10, -5), atol=1e-3), mirrored
    flipped = F.grid_sample(img.permute(0, 3, 1, 2), view_grid(1, "cpu", flip=torch.tensor([True])),
                            align_corners=False)[0, 0]
    assert torch.nonzero(flipped > 100)[:, 1].float().mean() < VIEW / 2

    # A mirrored dot must rotate in the same direction as its pose label.
    # Check both signs: testing the flip and the turn separately misses order errors.
    turns = torch.cat([theta, -theta])
    grid = view_grid(2, "cpu", turns, flip=torch.ones(2, dtype=torch.bool))
    dots = F.grid_sample(img.permute(0, 3, 1, 2).expand(2, -1, -1, -1), grid, align_corners=False)
    expected = roll_matrix(turns) @ FLIP @ torch.tensor([66., 0., 0.])
    for dot, point in zip(dots[:, 0], expected):
        ys, xs = torch.nonzero(dot > 100, as_tuple=True)
        centre = torch.stack([xs.float().mean(), ys.float().mean()]) - (VIEW - 1) / 2
        assert torch.allclose(centre, point[:2], atol=0.5), (centre, point)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def assess(row: dict) -> float:
    """app.assess_pose's score for a results.csv row (0-100)."""
    if not row.get("yaw"):
        return 0.0
    score = 100 - 350 * float(row["rel_error"]) - 9 * (11 - int(row["n_points"]))
    if row["ambiguous"] == "True":
        score -= 35
    if row.get("heur_yaw"):
        gap = abs((float(row["yaw"]) - float(row["heur_yaw"]) + 180) % 360 - 180)
        if gap > 15:
            score -= min(30, gap - 10)
    if float(row["det_score"]) < 0.9:
        score -= 15
    return max(0.0, score)


def label_image_ids() -> set[str]:
    ids = set()
    for line in (LABELS / "labels.jsonl").read_text(encoding="utf8").splitlines():
        if line.strip():
            row = json.loads(line)
            src = row.get("source") or {}
            if src.get("id"):
                ids.add(str(src["id"]))
            ids.add(Path(row.get("filename", "")).stem)
    return ids


def load_real(pseudo_path: Path | None = None):
    """Library crops with solver pseudo-labels, tag sets, and the human-label images removed."""
    idx = np.load(DATA / "crops/real_index.npz")
    crops = np.load(DATA / "crops/real.npy", mmap_mode="r")
    key = {(str(f), str(a), str(b)): i for i, (f, a, b) in enumerate(zip(idx["image"], idx["face"], idx["bbox"]))}
    n = len(idx["image"])
    ang, conf = np.full((n, 3), np.nan, np.float32), np.zeros(n, np.float32)
    with open(DATA / "pose_fitted/results.csv", encoding="utf8") as fh:
        for r in csv.DictReader(fh):
            i = key.get((r["image"].replace("\\", "/"), r["face"], r["bbox"]))
            if i is not None and r["yaw"]:
                ang[i] = [float(r[a]) for a in AXES]
                conf[i] = assess(r)
    if pseudo_path is not None and pseudo_path.exists():
        z = np.load(pseudo_path)
        ang, conf = z["angles"], z["conf"]
    stems = np.array([Path(str(f)).stem for f in idx["image"]])
    blocked = np.isin(stems, list(label_image_ids()))
    from manneko.pipeline.layout import excluded_ids
    excluded = excluded_ids(DATA)       # comic pages and collages (layout.csv; none without it)
    if excluded:
        blocked |= np.isin(stems, [str(i) for i in excluded])
    faces_per_image = {}
    for s in stems:
        faces_per_image[s] = faces_per_image.get(s, 0) + 1
    single = np.array([faces_per_image[s] == 1 for s in stems])
    tagmap = {}
    if (DATA / "candidates.parquet").exists():   # the HQ library has no tag table
        import pyarrow.parquet as pq
        tags = pq.read_table(DATA / "candidates.parquet", columns=["id", "tags"]).to_pandas()
        tagmap = {str(i): set(t.split()) for i, t in zip(tags["id"], tags["tags"])}
    profile = np.array([single[i] and "profile" in tagmap.get(s, ()) for i, s in enumerate(stems)])
    return dict(crops=crops, angles=ang, conf=conf, ok=idx["ok"], blocked=blocked, profile=profile,
                stems=stems, single=single, tagmap=tagmap, index=idx)


def load_synth(names=None, exclude=()):
    crops, angles, owner = [], [], []
    for path in sorted((SYNTH_DATA / "crops").glob("synth*_*.npz")):
        name = path.stem.split("_", 1)[1]
        if (names and name not in names) or name in exclude:
            continue
        z = np.load(path)
        crops.append(z["crops"])
        angles.append(z["angles"])
        owner += [name] * len(z["angles"])
    if not crops:
        return None
    return dict(crops=np.concatenate(crops), angles=np.concatenate(angles), owner=np.array(owner))


def load_human():
    rows = [json.loads(line) for line in (LABELS / "labels.jsonl").read_text(encoding="utf8").splitlines()
            if line.strip()]
    crops = np.load(DATA / "crops/labels.npy")
    rows = rows[:len(crops)]   # labels saved after the crops were cut wait for the next pose_data.py labels
    latest = {}
    for i, row in enumerate(rows):
        src = row.get("source") or {}
        key = src.get("key") or f"direct_{i}"
        pred = row.get("predicted")
        truth = [row["label"][a] for a in AXES]
        edited = pred is None or max(abs((pred[a] - row["label"][a] + 180) % 360 - 180) for a in AXES) > 3
        latest[key] = dict(i=i, truth=truth, edited=edited, mode=src.get("mode") or "direct", key=key)
    items = list(latest.values())
    return crops[[it["i"] for it in items]], items


# ---------------------------------------------------------------------------
# Human labels as training data (HQ branch, only with --split)
# ---------------------------------------------------------------------------

def human_rows(rows: list[dict], split: dict, images_dir: Path, which: str) -> list[dict]:
    """The latest label per source key in set `which` ("train"|"heldout"|"random").

    "random" is every random-mode label, whatever its image's split entry says (the split is
    per image, so a random label on an image already assigned "train" keeps that entry).
    "train" and "heldout" go by the image's split entry and never include random-mode
    labels. Labels without a split entry are left out of those two. A label whose library
    image (source.id) is no longer in images_dir is skipped; labels without an id keep their
    own image. Returns the row dicts themselves (not copies).
    """
    latest = {}
    for i, row in enumerate(rows):
        src = row.get("source") or {}
        latest[src.get("key") or f"direct_{i}"] = row
    assigned = split.get("assigned", {})
    if which == "random":
        picked = [r for r in latest.values() if is_random(r)]
    else:
        picked = [r for r in latest.values()
                  if not is_random(r) and (assigned.get(r.get("sha1")) or {}).get("split") == which]
    stems = None
    kept, missing = [], 0
    for r in picked:
        img_id = (r.get("source") or {}).get("id")
        if img_id is not None and img_id != "":
            if stems is None:
                stems = {p.stem for p in Path(images_dir).iterdir()} if Path(images_dir).is_dir() else set()
            if str(img_id) not in stems:
                missing += 1
                continue
        kept.append(r)
    if missing:
        print(f"human labels ({which}): skipped {missing} whose image is missing from {images_dir}", flush=True)
    return kept


def is_random(row: dict) -> bool:
    return (row.get("source") or {}).get("mode") == "random"


def human_weight(row: dict) -> float:
    """The labeller's confidence (1-10) as a weight; unrated labels count half."""
    c = row.get("human_confidence")
    return 0.5 if c is None else float(c) / 10


def human_libraries(split: dict, also=()) -> list[tuple[Path, Path, dict, list[dict]]]:
    """(data, labels, split, label rows) of the library being trained plus each --also-labels
    library (its split is <labels>/split.json)."""
    from manneko.pipeline.hq import load_split
    libs = [(Path(DATA), Path(LABELS), split, read_label_rows())]
    for data, labels in also:
        rows = read_label_rows(labels)
        libs.append((Path(data), Path(labels), load_split(Path(labels) / "split.json"), rows))
    return libs


def merged_held(libs) -> np.ndarray:
    """dHashes of every held-out or random label image in any of the libraries: a picture of
    one library's test image in another must not be trained on either."""
    return np.unique(np.concatenate([held_hashes(sp, rows) for _, _, sp, rows in libs] or
                                    [np.zeros(0, np.uint64)])).astype(np.uint64)


def load_human_train(split: dict, also=()) -> dict | None:
    """Crops, rotations and weights of the train-split human labels of every library given, or
    None if there are none."""
    return pooled_human_train(human_libraries(split, also))


def pooled_human_train(libs, *, protect=()):
    """Extra libraries in protect contribute holdout hashes but no training labels."""
    held = merged_held([*libs, *protect])
    parts = []
    for data, labels, sp, rows in libs:
        part = _human_train_one(data, labels, sp, rows, held)
        if part is not None:
            print(f"human labels from {labels}: {len(part['rots'])}", flush=True)
            parts.append(part)
    if not parts:
        return None
    return {k: np.concatenate([p[k] for p in parts]) for k in ("crops", "rots", "weights")}


def _human_train_one(data, labels, split, rows, held) -> dict | None:
    train = human_rows(rows, split, Path(data) / "images", "train")
    # A near-duplicate of a test image must not be learned from: drop train labels whose
    # image is within SPLIT_DIST of a held-out or random label image (of any library).
    assigned = split.get("assigned", {})
    own = np.array([assigned[r["sha1"]]["hash"] for r in train], np.uint64)
    near = near_hashes(own, held)
    if near.any():
        print(f"human labels: {int(near.sum())} train labels near a held-out/random image left out", flush=True)
    train = [r for r, n in zip(train, near) if not n]
    if not train:
        return None
    crops = np.load(Path(data) / "crops/labels.npy", mmap_mode="r")
    index_path = Path(data) / "crops/labels_index.json"
    index = json.loads(index_path.read_text(encoding="utf8")) if index_path.exists() else None
    pos = {id(r): i for i, r in enumerate(rows)}
    keep, uncut, blank = [], 0, 0
    for r in train:
        i = pos[id(r)]
        if i >= len(crops) or (index is not None and (i >= len(index) or index[i] != r.get("sha1"))):
            uncut += 1
        elif not crops[i].any():
            blank += 1
        else:
            keep.append(i)
    if uncut:
        print(f"human labels: {uncut} saved after the crops were cut (run pose_data labels)", flush=True)
    if blank:
        print(f"human labels: {blank} with a blank crop (image missing when cut)", flush=True)
    if not keep:
        return None
    ang = np.array([[rows[i]["label"][a] for a in AXES] for i in keep], np.float32)
    return dict(crops=np.ascontiguousarray(crops[keep]), rots=angles_to_matrix_np(ang),
                weights=np.array([human_weight(rows[i]) for i in keep], np.float32))


def read_dhashes(path: Path) -> dict[str, int]:
    """Image id -> dHash from a library's sources.csv (empty if there is none)."""
    if not Path(path).exists():
        return {}
    with open(path, newline="", encoding="utf8") as fh:
        return {r["id"]: int(r["dhash"]) for r in csv.DictReader(fh) if r.get("dhash")}


def read_label_rows(labels=None) -> list[dict]:
    path = Path(labels or LABELS) / "labels.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines() if line.strip()]


def held_hashes(split: dict, rows: list[dict] = ()) -> np.ndarray:
    """dHashes of every held-out or random label image: split entries marked heldout/random,
    plus the images of random-mode labels whose entry says train."""
    assigned = split.get("assigned", {})
    held = {e["hash"] for e in assigned.values() if e["split"] in ("heldout", "random")}
    held |= {assigned[r["sha1"]]["hash"] for r in rows if is_random(r) and r.get("sha1") in assigned}
    return np.array(sorted(held), np.uint64)


def near_hashes(h: np.ndarray, held: np.ndarray, dist: int | None = None) -> np.ndarray:
    """Per hash in h: within `dist` (default SPLIT_DIST) bits of any hash in held?"""
    from manneko.pipeline.hq import SPLIT_DIST
    dist = SPLIT_DIST if dist is None else dist
    h, held = np.asarray(h, np.uint64), np.asarray(held, np.uint64)
    near = np.zeros(len(h), bool)
    if not len(held):
        return near
    for s in range(0, len(h), 4096):
        bits = np.bitwise_count(h[s:s + 4096, None] ^ held[None, :])
        near[s:s + 4096] = (bits <= dist).any(1)
    return near


def near_held_out(stems: np.ndarray, dhashes: dict[str, int], split: dict, dist: int | None = None,
                  rows: list[dict] = ()) -> np.ndarray:
    """Per face: is its image within `dist` bits of a held-out or random label image?"""
    held = held_hashes(split, rows)
    out = np.zeros(len(stems), bool)
    if not len(held) or not len(stems):
        return out
    uniq, inv = np.unique(np.asarray(stems).astype(str), return_inverse=True)
    has = np.array([u in dhashes for u in uniq])
    h = np.array([dhashes.get(u, 0) for u in uniq], np.uint64)
    return (near_hashes(h, held, dist) & has)[inv.reshape(-1)]


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------

def tilt_of(r: torch.Tensor) -> torch.Tensor:
    """How far the head is turned in the picture plane, radians, clockwise positive.

    This is the tilt of the eye line on screen: the turn that, undone, leaves a head with no
    roll of its own (so a level head is left alone however far it looks up or sideways). In
    a near side view the eye line points at the viewer and its tilt is undefined; there the
    lean of the head's vertical axis is used instead.
    """
    eye_line = torch.atan2(r[:, 1, 0], r[:, 0, 0])
    head_axis = torch.atan2(-r[:, 0, 1], r[:, 1, 1])
    return torch.where(torch.hypot(r[:, 0, 0], r[:, 1, 0]) > 0.2, eye_line, head_axis)


@torch.inference_mode()
def _predict_raw(model, crops, device, batch, straighten, min_tilt, turn_deg, scale):
    """Rotation per crop (averaged with the mirrored view) and the angle between the two views.

    The network mostly saw upright heads, so a strongly tilted or sideways head is first
    measured roughly, then the crop is turned upright by that tilt and measured again
    (`straighten` rounds), and the turn is added back to the result.

    turn_deg: per crop, the turn (degrees, clockwise) estimate_pose --turns found the face at,
    i.e. the turn of the picture that shows the head upright. Those crops get their first look
    already turned by it, as if a straighten round had found a lean of -turn. None or 0 = as before.
    """
    model.eval()
    fl = FLIP.to(device)

    def look(x, theta):
        n = len(x)
        grid = view_grid(n, device, theta, scale=torch.full((n,), scale, device=device))
        v = F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)
        v = normalise(v).contiguous(memory_format=torch.channels_last)
        with torch.autocast("cuda", enabled=device.startswith("cuda")):
            a = model(v)
            b = model(v.flip(3))
        b = fl @ b @ fl
        gap = torch.rad2deg(geodesic(a, b))
        u, _, vt = torch.linalg.svd((a + b) / 2)
        d = torch.det(u @ vt)
        u = torch.cat([u[:, :, :2], u[:, :, 2:] * d.view(-1, 1, 1)], 2)
        return u @ vt, gap

    rots, gaps = [], []
    for s in range(0, len(crops), batch):
        # Cached crops are read-only memory maps. Torch expects writable storage.
        c = torch.from_numpy(np.require(crops[s:s + batch], requirements=["C", "W"])).to(device)
        if c.shape[-1] == 4:
            a = c[..., 3:].float() / 255
            c = (c[..., :3].float() * a + 235 * (1 - a)).to(torch.uint8)
        x = c.permute(0, 3, 1, 2).float()
        seed = None
        if turn_deg is not None:
            t = torch.as_tensor(np.asarray(turn_deg[s:s + batch], dtype=np.float32), device=device)
            if (t != 0).any():
                seed = torch.deg2rad(t)
        if seed is None:
            r, gap = look(x, None)
            turned = torch.zeros(len(x), device=device)   # how far each crop has been turned back so far
            seeded = None
        else:
            # A face found at turn T leans -T in the picture: turn the content by T to see it upright,
            # then R_original = Rz(-T) R_upright, exactly as a straighten round with lean = -T.
            seeded = seed != 0
            r, gap = look(x, seed)
            r[seeded] = torch.bmm(roll_matrix(-seed[seeded]), r[seeded])
            turned = -seed
        for round_ in range(straighten):
            lean = tilt_of(r)                              # of the head in the original picture
            off = lean - turned
            if seeded is not None:
                off = torch.where(seeded, wrap_rad(off), off)   # a lean of +180 vs a turn of -180 is no gap
            todo = off.abs() > math.radians(min_tilt)
            if round_:
                # A second look only for heads that were far from upright: their first, rough
                # reading is the least reliable. Mild tilts are fine after one turn.
                todo &= turned.abs() > math.radians(35)
            if not todo.any():
                break
            # Turning the content by -lean puts the head upright; R_original = Rz(lean) R_upright.
            r2, gap2 = look(x[todo], -lean[todo])
            r[todo] = torch.bmm(roll_matrix(lean[todo]), r2)
            gap[todo] = gap2
            turned[todo] = lean[todo]
        rots.append(r.cpu().numpy())
        gaps.append(gap.cpu().numpy())
    return np.concatenate(rots), np.concatenate(gaps)


def refine_views(model, crops, device, raw, gaps, *, strategy, batch=96, straighten=2, min_tilt=25., turn_deg=None):
    """Combine nearby rotations from different crops, keeping the original as the anchor."""
    # trace(R.T @ V) = 1 + 2 cos(distance). A far-away view may be a different
    # face in the crop. Never allow several such guesses to outvote the anchor.
    cutoff = 1 + 2 * math.cos(math.radians(20))
    total = raw.copy()

    def include(indices, scale, rounds, *, check_mirror=False, turns=None):
        if turns is None and turn_deg is not None:
            turns = np.asarray(turn_deg)[indices]
        other, mirror = _predict_raw(model, crops[indices], device, batch, rounds, min_tilt, turns, scale)
        accept = np.einsum("nij,nij->n", raw[indices], other) >= cutoff
        if check_mirror:
            accept &= mirror < gaps[indices]
        total[indices] += np.where(accept[:, None, None], other, 0)

    lean = tilt_of(torch.from_numpy(raw)).numpy()
    tilted = np.flatnonzero(np.abs(lean) > math.radians(min_tilt))
    if strategy == "danbooru":
        include(slice(None), 1.0, straighten)
    elif strategy != "hq":
        raise ValueError(f"Unknown view strategy: {strategy}")
    if len(tilted):
        include(tilted, .75, straighten)
        if strategy == "hq":
            # Lean is in original image coordinates, including any detector turn.
            # Sample either side of upright without straightening away the offset.
            upright = -np.degrees(lean[tilted])
            for offset in (15., -15.):
                include(tilted, NOMINAL, 0, turns=upright + offset)
        elif straighten:
            # The projected eye line becomes unstable on side views. Keep the
            # unstraightened reading only when its mirror check is more consistent.
            include(tilted, NOMINAL, 0, check_mirror=True)
    # Project the sum onto SO(3), avoiding wraparound in yaw/pitch/roll.
    changed = np.any(total != raw, axis=(1, 2))
    u, _, vt = np.linalg.svd(total[changed])
    u[:, :, 2] *= np.sign(np.linalg.det(u @ vt))[:, None]
    total[changed] = u @ vt
    return total


def predict(model, crops, device, batch: int = 96, straighten: int = 2, min_tilt: float = 25.0,
            turn_deg: np.ndarray | None = None, *, for_fusion=False, multiview=None):
    """Return calibrated rotations and mirror gaps. Fusion can also request the original
    angles for its agreement check. Extra views never change that check or the mirror gaps.
    """
    raw, gaps = _predict_raw(model, crops, device, batch, straighten, min_tilt, turn_deg, NOMINAL)
    estimate = raw
    if multiview:
        estimate = refine_views(model, crops, device, raw, gaps, batch=batch, straighten=straighten,
                                min_tilt=min_tilt, turn_deg=turn_deg, strategy=multiview)
    profile = getattr(model, "yaw_profile", yaw_calibration.PROFILES["shared"])
    rotations = yaw_calibration.correct(estimate, getattr(model, "yaw_strength", 0.0), profile)
    if for_fusion:
        agreement = raw if profile.raw_agreement else None
        if multiview and not profile.raw_agreement:
            agreement = yaw_calibration.correct(raw, getattr(model, "yaw_strength", 0.0), profile)
        return rotations, gaps, matrix_to_angles_np(agreement) if agreement is not None else None
    return rotations, gaps


def report(name, est_ang, items, subset=None):
    errs, geo = [], []
    for a, it in zip(est_ang, items):
        if subset and not subset(it):
            continue
        errs.append(np.abs((np.array(a) - it["truth"] + 180) % 360 - 180))
        r = ep.angles_to_rotation(*a).T @ ep.angles_to_rotation(*it["truth"])
        geo.append(math.degrees(math.acos(np.clip((np.trace(r) - 1) / 2, -1, 1))))
    errs, geo = np.array(errs), np.array(geo)
    if not len(geo):
        print(f"  {name:26s} n={0:3d}", flush=True)
        return geo
    print(f"  {name:26s} n={len(geo):3d}  MAE y/p/r {errs[:, 0].mean():5.1f} {errs[:, 1].mean():5.1f} "
          f"{errs[:, 2].mean():5.1f}  rot mean {geo.mean():5.1f} med {np.median(geo):5.1f}  "
          f">15: {np.mean(geo > 15) * 100:3.0f}%  >30: {np.mean(geo > 30) * 100:3.0f}%", flush=True)
    return geo


def evaluate(model, device, real=None, synth_val=None, verbose=True, split=False):
    """split: training used --split, so the human labels include the train-split ones."""
    crops, items = load_human()
    out = {}
    if not items:
        print("Human labels: no human labels to score", flush=True)
        ang, gap = np.zeros((0, 3), np.float32), np.zeros(0, np.float32)
    else:
        rots, gap = predict(model, crops, device)
        ang = matrix_to_angles_np(rots)
        print("Human labels (all HQ labels, train split included):" if split
              else "Human labels (never trained on):")
        for label, sub in (("all", None), ("random queue", lambda it: it["mode"] == "random"),
                           ("edited by human", lambda it: it["edited"])):
            out[label] = report(label, ang, items, sub)
    if synth_val is not None:
        r, _ = predict(model, synth_val["crops"], device)
        gt = torch.from_numpy(angles_to_matrix_np(synth_val["angles"]))
        g = torch.rad2deg(geodesic(torch.from_numpy(r).float(), gt)).numpy()
        yaw = np.abs(synth_val["angles"][:, 0])
        print(f"Held-out 3D models: rot mean {g.mean():.1f} med {np.median(g):.1f} | by |yaw| "
              + "  ".join(f"{lo}-{hi}: {g[(yaw >= lo) & (yaw < hi)].mean():.1f}" for lo, hi in
                          ((0, 30), (30, 60), (60, 80), (80, 110))), flush=True)
        out["synth"] = g
    if real is not None:
        sel = np.flatnonzero(real["profile"] & real["ok"])
        if len(sel):
            r, _ = predict(model, real["crops"][np.sort(sel)], device)
            yaw = np.abs(matrix_to_angles_np(r)[:, 0])
            print(f"Danbooru 'profile' faces (n={len(sel)}): |yaw| median {np.median(yaw):.0f}, "
                  f"share with |yaw|>=60: {np.mean(yaw >= 60) * 100:.0f}%", flush=True)
    return out, ang, gap


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def batches(real, synth, args, rng, human=None):
    """Background threads producing (synth crops, synth R, real crops, real R, real weight, profile crops,
    human crops, human R, human weight); the human items are None without a human stream."""
    q: queue.Queue = queue.Queue(maxsize=6)
    usable = real["ok"] & ~real["blocked"]
    pseudo = np.flatnonzero(usable & (real["conf"] >= args.min_conf) & (np.abs(real["angles"][:, 0]) <= args.max_yaw))
    pseudo_rot = angles_to_matrix_np(real["angles"][pseudo])
    pseudo_w = np.clip(real["conf"][pseudo] / 100, 0.3, 1.0).astype(np.float32)
    prof = np.flatnonzero(usable & real["profile"])
    synth_rot = angles_to_matrix_np(synth["angles"])
    # Sample synthetic frames evenly over models.
    names = sorted(set(synth["owner"]))
    by_model = [np.flatnonzero(synth["owner"] == m) for m in names]
    print(f"train data: {len(synth_rot):,} synthetic frames from {len(names)} models, "
          f"{len(pseudo):,} pseudo-labelled drawings, {len(prof):,} profile-tagged drawings", flush=True)

    def work():
        while True:
            si = np.array([rng.choice(by_model[rng.integers(len(by_model))]) for _ in range(args.n_synth)])
            pi = np.sort(rng.choice(len(pseudo), args.n_pseudo, replace=False))
            item = [synth["crops"][si], synth_rot[si], np.asarray(real["crops"][pseudo[pi]]), pseudo_rot[pi],
                    pseudo_w[pi]]
            item.append(np.asarray(real["crops"][np.sort(rng.choice(prof, args.n_profile, replace=False))])
                        if len(prof) >= args.n_profile and args.n_profile else None)
            if human is not None:
                hi = rng.integers(len(human["rots"]), size=args.n_human)   # with replacement
                item += [human["crops"][hi], human["rots"][hi], human["weights"][hi]]
            else:
                item += [None, None, None]
            q.put(item)

    for _ in range(3):
        threading.Thread(target=work, daemon=True).start()
    while True:
        yield q.get()


def checkpoint_args(args) -> dict:
    """The run's options for the checkpoint, paths as text: torch.load's default
    (weights_only) refuses pathlib objects, so a checkpoint holding them would not load."""
    return {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}


def train(args) -> None:
    self_test()
    device = "cuda:0"
    torch.backends.cudnn.benchmark = True
    rng = np.random.default_rng(args.seed)
    real = load_real(args.pseudo)
    human = None
    if args.split is not None:
        from manneko.pipeline.hq import load_split
        split = load_split(args.split)
        also = [tuple(Path(x) for x in pair.split("=", 1)) for pair in args.also_labels]
        # Pictures near a held-out or random label image (of any library) stay out of the
        # pseudo-labels too.
        libs = human_libraries(split, also)
        merged = {"assigned": {k: v for _, _, sp, _ in libs for k, v in sp.get("assigned", {}).items()}}
        near = near_held_out(real["stems"], read_dhashes(DATA / "sources.csv"), merged,
                             rows=[r for *_, rows in libs for r in rows])
        real["blocked"] = real["blocked"] | near
        print(f"split {args.split}: {int(near.sum()):,} library faces near held-out label images blocked",
              flush=True)
        human = load_human_train(split, also) if args.n_human > 0 else None
        if human is None:
            print("no train-split human labels: training without the human stream", flush=True)
        else:
            print(f"human stream: {len(human['rots'])} train-split labels, {args.n_human} per step, "
                  f"weight x{args.human_weight}", flush=True)
    synth = load_synth(exclude=HOLDOUT_MODELS)
    synth_val = load_synth(names=HOLDOUT_MODELS)
    if synth_val is not None and len(synth_val["angles"]) > 600:
        keep = np.random.default_rng(0).choice(len(synth_val["angles"]), 600, replace=False)
        synth_val = {k: v[keep] for k, v in synth_val.items()}
    model = PoseNet().to(device).to(memory_format=torch.channels_last)
    if args.init:
        model.load_state_dict(torch.load(args.init, map_location=device)["model"])
    decay, no_decay = [], []
    for n_, p in model.backbone.named_parameters():
        if n_.startswith("stem") or any(n_.startswith(f"stages.{i}.") for i in range(model.frozen)):
            p.requires_grad_(False)
            continue
        (no_decay if p.ndim <= 1 else decay).append(p)
    opt = torch.optim.AdamW([{"params": decay, "lr": args.lr, "weight_decay": 0.05},
                             {"params": no_decay, "lr": args.lr, "weight_decay": 0.0},
                             {"params": model.head.parameters(), "lr": args.lr * 20, "weight_decay": 0.0}])
    base = [g["lr"] for g in opt.param_groups]
    scaler = torch.amp.GradScaler("cuda")
    cap, eps = math.radians(args.cap), math.radians(args.eps)
    OUT.mkdir(parents=True, exist_ok=True)
    stream = batches(real, synth, args, rng, human)
    log = dict(s=0.0, p=0.0, t=0.0, h=0.0, n=0)
    start = time.time()
    for step in range(1, args.steps + 1):
        warm = min(1.0, step / max(1, args.warmup))
        cos = 0.5 * (1 + math.cos(math.pi * step / args.steps))
        for g, b in zip(opt.param_groups, base):
            g["lr"] = b * warm * (0.02 + 0.98 * cos)
        sc, sr, pc, pr, pw, tc, hc, hr, hw = next(stream)
        sc, sr = torch.from_numpy(sc).to(device), torch.from_numpy(sr).to(device)
        pc, pr, pw = torch.from_numpy(pc).to(device), torch.from_numpy(pr).to(device), torch.from_numpy(pw).to(device)
        xp, rp = augment(pc, pr, True)
        xs, rs = augment(sc, sr, True, bg_source=xp * 127.5 + 127.5)
        parts = [xs, xp]
        n_tag = 0
        if tc is not None:
            xt, _ = augment(torch.from_numpy(tc).to(device), torch.eye(3, device=device).repeat(len(tc), 1, 1), True,
                            max_roll=20.0)
            parts.append(xt)
            n_tag = len(xt)
        if hc is not None:
            xh, rh = augment(torch.from_numpy(hc).to(device), torch.from_numpy(hr).to(device), True)
            parts.append(xh)
        x = torch.cat(parts).contiguous(memory_format=torch.channels_last)
        model.train()
        with torch.autocast("cuda"):
            pred = model(x)
        ps, pp = pred[:len(xs)], pred[len(xs):len(xs) + len(xp)]
        off = len(xs) + len(xp)
        loss_s = geodesic(ps, rs).mean()
        gp = geodesic(pp, rp)
        # Pseudo-labels are rough: anything within eps counts as agreement (so the solver's
        # small biases are not copied), and errors past the cap stop pulling (outliers).
        if args.pseudo_axes == "all":
            loss_p = (torch.where(gp < cap, F.relu(gp - eps), gp.detach()) * pw).mean()
        else:
            # Yaw and roll only. The solver's pitch follows face proportions (short faces read
            # as looking up), and a network taught that pitch repeats the mistake; pitch is
            # learned from the rendered heads, whose proportions are varied on purpose.
            dy = wrap_rad(yaw_of(pp) - yaw_of(rp)).abs()
            dr = wrap_rad(roll_of(pp) - roll_of(rp)).abs()
            both = F.relu(dy - eps) + F.relu(dr - eps)
            loss_p = (torch.where(dy + dr < cap, both, both.detach()) * pw).mean()
        loss = loss_s + args.w_pseudo * loss_p
        loss_t = torch.zeros((), device=device)
        if tc is not None and step > args.tag_after:
            side = pred[off:off + n_tag][:, 0, 2].abs()     # |sin yaw * cos pitch|: 1 = pure side view
            loss_t = F.relu(args.profile_min - side).mean()
            loss = loss + args.w_tag * loss_t
        if hc is not None:
            # Human labels are exact enough to trust on every axis: no free zone, no cap.
            gh = geodesic(pred[off + n_tag:], rh)
            loss = loss + (gh * torch.from_numpy(hw).to(device)).mean() * args.human_weight
            log["h"] += gh.mean().item()
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        scaler.step(opt)
        scaler.update()
        log["s"] += loss_s.item(); log["p"] += gp.mean().item(); log["t"] += loss_t.item(); log["n"] += 1
        if step % 100 == 0:
            n = log["n"]
            hum = f"human {math.degrees(log['h'] / n):5.1f} deg  " if human is not None else ""
            print(f"step {step}/{args.steps}  synth {math.degrees(log['s'] / n):5.1f} deg  pseudo "
                  f"{math.degrees(log['p'] / n):5.1f} deg  tag {log['t'] / n:.3f}  {hum}"
                  f"{(time.time() - start) / step:.2f} s/step", flush=True)
            log = dict(s=0.0, p=0.0, t=0.0, h=0.0, n=0)
        if step % args.eval_every == 0 or step == args.steps:
            evaluate(model, device, real, synth_val, split=args.split is not None)
            torch.save({"model": model.state_dict(), "step": step, "args": checkpoint_args(args)},
                       OUT / f"{args.name}.pt")
    print(f"saved {OUT / (args.name + '.pt')}")


def load_model(name: str, device: str):
    return model_from_checkpoint(torch.load(OUT / f"{name}.pt", map_location=device), device)


def model_from_checkpoint(checkpoint, device: str):
    model = PoseNet(pretrained=False).to(device).to(memory_format=torch.channels_last)
    model.load_state_dict(checkpoint["model"])
    model.yaw_strength = checkpoint.get("yaw_strength", 0.0)
    model.yaw_profile = yaw_calibration.PROFILES[checkpoint.get("yaw_profile", "shared")]
    return model.eval()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["train", "eval", "predict", "selftest"])
    ap.add_argument("--name", default="pose_net")
    ap.add_argument("--data", type=Path, default=ROOT / "data", help="library folder (crops, pose_fitted, candidates)")
    ap.add_argument("--labels", type=Path, default=ROOT / "labels", help="folder with labels.jsonl")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--lr", type=float, default=8e-5)
    ap.add_argument("--n-synth", type=int, default=20)
    ap.add_argument("--n-pseudo", type=int, default=20)
    ap.add_argument("--n-profile", type=int, default=8)
    ap.add_argument("--min-conf", type=float, default=70, help="pseudo-labels: minimum solver confidence")
    ap.add_argument("--max-yaw", type=float, default=60, help="pseudo-labels: only where the solver is reliable")
    ap.add_argument("--cap", type=float, default=30, help="pseudo-label errors above this many degrees are ignored")
    ap.add_argument("--eps", type=float, default=8, help="pseudo-label errors below this many degrees are free")
    ap.add_argument("--w-pseudo", type=float, default=1.0)
    ap.add_argument("--pseudo-axes", choices=["all", "yr"], default="all",
                    help="what the solver's angles supervise on real drawings: all axes, or yaw and roll only")
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--w-tag", type=float, default=0.3)
    ap.add_argument("--profile-min", type=float, default=0.85)
    ap.add_argument("--tag-after", type=int, default=600)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init", type=Path, help="start from this checkpoint")
    ap.add_argument("--pseudo", type=Path, help="npz with angles+conf replacing the stored solver poses")
    ap.add_argument("--split", type=Path,
                    help="split.json: train on the train-split human labels and keep pictures near held-out "
                         "label images out of the pseudo-labels (HQ branch)")
    ap.add_argument("--also-labels", action="append", default=[], metavar="DATA=LABELS",
                    help="with --split: also learn from this library's train-split labels (its split is "
                         "LABELS/split.json, its crops DATA/crops/labels.npy); repeatable")
    ap.add_argument("--n-human", type=int, default=4, help="with --split: human labels per step")
    ap.add_argument("--human-weight", type=float, default=2.0, help="with --split: human loss weight")
    args = ap.parse_args()
    global DATA, LABELS
    DATA, LABELS = args.data, args.labels
    sys.stdout.reconfigure(errors="replace")
    if args.mode == "selftest":
        self_test()
        print("augmentation self-test ok")
        return
    if args.mode == "train":
        train(args)
        return
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model = load_model(args.name, device)
    if args.mode == "eval":
        evaluate(model, device, load_real(), load_synth(names=HOLDOUT_MODELS))
        return
    real = load_real()
    idx = real["index"]
    turn = idx["turn"] if "turn" in idx.files else None   # faces found turned (estimate_pose --turns)
    if turn is not None and turn.any():
        print(f"{int((turn != 0).sum()):,} turned faces: first look turned upright", flush=True)
    rots, gap, raw = predict(model, real["crops"], device, turn_deg=turn, for_fusion=True)
    (DATA / "pose_net").mkdir(exist_ok=True)
    np.savez_compressed(DATA / "pose_net/library.npz", image=real["index"]["image"], face=real["index"]["face"],
                        bbox=real["index"]["bbox"], rot=rots.astype(np.float32), flip_gap=gap.astype(np.float32),
                        angles=matrix_to_angles_np(rots), checkpoint=args.name,
                        **({"agreement_angles": raw} if raw is not None else {}))
    print(f"{len(rots):,} predictions -> {DATA / 'pose_net/library.npz'}")


if __name__ == "__main__":
    main()

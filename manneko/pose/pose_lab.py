"""Shared helpers for pose experiments on cached landmarks (see landmark_cache.py).

Loads the human labels and the rendered ground truth, and scores any estimator
`fn(kps[P,28,3], (h, w)) -> dict(yaw, pitch, roll) | None` on both.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from manneko.pose import estimate_pose as ep
from manneko import ROOT

AXES = ("yaw", "pitch", "roll")
FITTED = {k: tuple(v) for k, v in json.loads((ROOT / "data/template_fitted.json").read_text()).items()}


def wrap(d):
    return (np.asarray(d) + 180) % 360 - 180


def geodesic(a, b) -> float:
    r = ep.angles_to_rotation(*a).T @ ep.angles_to_rotation(*b)
    return math.degrees(math.acos(np.clip((np.trace(r) - 1) / 2, -1, 1)))


def load_labels(path=None):
    """Human labels with cached landmarks: list of dicts(kps, shape, truth, mode, edited, conf, key)."""
    z = np.load(path or ROOT / "data/landmarks/labels.npz", allow_pickle=False)
    latest = {}
    for i, raw in enumerate(z["rows"]):
        row = json.loads(str(raw))
        src = row.get("source") or {}
        key = src.get("key") or f"direct_{i}"
        pred = row.get("predicted")
        truth = [row["label"][a] for a in AXES]
        edited = pred is None or max(abs(wrap(pred[a] - row["label"][a])) for a in AXES) > 3
        latest[key] = dict(kps=z["kps"][i], shape=tuple(z["shape"][i]), truth=truth, mode=src.get("mode") or "direct",
                           edited=bool(edited), conf=row.get("human_confidence"), key=key, image=row["image"],
                           bbox=row["bbox"], predicted=[pred[a] for a in AXES] if pred else None)
    return list(latest.values())


def load_renders(sets=None):
    """Rendered frames with known angles: list of dicts(kps, shape, truth, set, file)."""
    out = []
    for path in sorted((ROOT / "data/renders").glob("*/landmarks_tta.npz")):
        if sets and path.parent.name not in sets:
            continue
        z = np.load(path, allow_pickle=False)
        for i in range(len(z["image"])):
            out.append(dict(kps=z["kps"][i], shape=tuple(z["shape"][i]), truth=list(z["truth"][i]),
                            set=path.parent.name, file=str(z["image"][i])))
    return out


def solve(kp, shape, template=FITTED, focal=3.0, min_score=0.3, **kw):
    """The stock solver on one 28x3 landmark set."""
    K = ep.camera_matrix(shape[1], shape[0], focal)
    return ep.solve_pose(ep.semantic_points(kp, min_score), template, K, **kw)


def score(items, fn, name="", verbose=True, subset=None):
    """Errors of estimator fn over items. Returns dict of arrays; prints one line."""
    errs, geo, miss = [], [], 0
    for it in items:
        if subset and not subset(it):
            continue
        p = fn(it["kps"], it["shape"])
        if p is None:
            miss += 1
            continue
        est = [p[a] for a in AXES]
        errs.append(np.abs(wrap(np.array(est) - it["truth"])))
        geo.append(geodesic(est, it["truth"]))
    errs, geo = np.array(errs).reshape(-1, 3), np.array(geo)
    if verbose and len(geo):
        print(f"{name:34s} n={len(geo):4d} miss={miss:3d}  MAE y/p/r {errs[:, 0].mean():5.1f} {errs[:, 1].mean():5.1f} "
              f"{errs[:, 2].mean():5.1f}  rot mean {geo.mean():5.1f} med {np.median(geo):5.1f}  "
              f">15: {np.mean(geo > 15) * 100:4.0f}%  >30: {np.mean(geo > 30) * 100:4.0f}%")
    return dict(errs=errs, geo=geo, miss=miss)

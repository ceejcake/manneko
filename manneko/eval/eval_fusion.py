"""Score the solver, the pose network and their combination on data neither was fitted to.

  * human labels (labels/labels.jsonl)        real drawings, never trained on
  * grid renders of held-out 3D models        exact angles, characters the network never saw
  * grid renders of the training 3D models    exact angles, seen characters (reported apart)

    python -m manneko.eval.eval_fusion [--name v1]          # run with .venv-gpu
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import torch

from manneko.pose import pose_fusion as pf
from manneko.pose import pose_lab as pl
from manneko.pose import pose_net as pn
from manneko import ROOT


def solver_row(kp, shape):
    p = pl.solve(kp, shape)
    if p is None:
        return None
    from manneko.pose import estimate_pose as ep
    pts = ep.semantic_points(kp, 0.3)
    hy, _ = ep.heuristic_angles(pts, pl.FITTED)
    return dict(yaw=p["yaw"], pitch=p["pitch"], roll=p["roll"], n_points=p["n_points"], rel_error=p["rel_error"],
                ambiguous=p["ambiguous"], heur_yaw="" if hy is None else hy, det_score=1.0)


def predictions(model, device, crops, solvers, v4):
    if v4:
        from manneko.pose import pose_v4
        net, gaps, turns, support = pose_v4.predict(model, crops, device, solvers)
        return [(n, float(g), dict(turns=int(t), view_gap=float(d)))
                for n, g, t, d in zip(net, gaps, turns, support)]
    rots, gaps = pn.predict(model, crops, device)
    return [(n, float(g), {}) for n, g in zip(pn.matrix_to_angles_np(rots), gaps)]


def collect(model, device, v4=False, landmarks=None):
    """[(group, truth, solver_row, net_angles, flip_gap, meta)]"""
    out = []
    labels = pl.load_labels(landmarks)
    crops, items = pn.load_human()
    by_key = {it["key"]: it for it in labels}
    if len(items) != len(labels) or any(it["truth"] != by_key.get(it["key"], {}).get("truth") for it in items):
        raise ValueError("Refresh both caches with python -m manneko.pose.pose_data labels and python -m manneko.pose.landmark_cache labels")
    solvers = [solver_row(by_key[it["key"]]["kps"][0], by_key[it["key"]]["shape"]) for it in items]
    results = predictions(model, device, crops, solvers, v4)
    for it, s, (n, g, meta) in zip(items, solvers, results, strict=True):
        out.append(("human", it["truth"], s, n, g,
                    dict(edited=it["edited"], mode=it["mode"], key=it["key"], **meta)))
    for path in sorted((ROOT / "data/crops").glob("grid_*.npz")):
        name = path.stem[5:]
        if name == "Seed-san":
            continue     # its grid render is mis-framed (no eye bones); synthetic set is fine
        z = np.load(path)
        lm = np.load(ROOT / "data/renders" / name / "landmarks_tta.npz")
        if not np.array_equal(z["files"], lm["image"]) or not np.allclose(z["angles"], lm["truth"]):
            raise ValueError(f"Grid crop and landmark order differ for {name}")
        solvers = [solver_row(k[0], tuple(shape)) for k, shape in zip(lm["kps"], lm["shape"])]
        results = predictions(model, device, z["crops"], solvers, v4)
        group = "render-heldout" if name in pn.HOLDOUT_MODELS else "render-seen"
        for angles, s, (n, g, meta) in zip(z["angles"], solvers, results, strict=True):
            out.append((group, list(angles), s, n, g, dict(set=name, **meta)))
    return out


def line(name, geo, total=None):
    geo = np.array(geo)
    if not len(geo):
        return f"  {name:30s} n=  0"
    miss = "" if total is None else f" no-pose {total - len(geo):3d}"
    return (f"  {name:30s} n={len(geo):4d}{miss}  mean {geo.mean():5.1f}  median {np.median(geo):5.1f}  "
            f">15: {np.mean(geo > 15) * 100:3.0f}%  >30: {np.mean(geo > 30) * 100:3.0f}%")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name")
    ap.add_argument("--landmarks", type=Path, help="override the cached human landmarks file")
    ap.add_argument("--v4", action="store_true", help="use adaptive fusion and rotated views")
    args = ap.parse_args()
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    from manneko.pose import pose_v4
    model = pn.load_model(args.name or (pose_v4.CHECKPOINT if args.v4 else "v1"), device)
    data = collect(model, device, args.v4, args.landmarks)
    scratch = ROOT / "tools/scratch"
    scratch.mkdir(exist_ok=True)
    filename = "fusion_eval_v4.npy" if args.v4 else "fusion_eval.npy"
    np.save(scratch / filename, np.array(data, dtype=object), allow_pickle=True)

    def combine(s, n, g, meta):
        if args.v4:
            return pf.fuse_v4(s, n, g, turns=meta["turns"], view_gap=meta["view_gap"])
        return pf.fuse(s, n, g)

    for group in ("human", "render-heldout", "render-seen"):
        rows = [d for d in data if d[0] == group]
        print(f"\n=== {group}: {len(rows)} faces ===")
        subsets = [("all", lambda m, t: True)]
        if group == "human":
            subsets += [("random queue", lambda m, t: m["mode"] == "random"), ("edited by human", lambda m, t: m["edited"])]
        else:
            subsets += [("|yaw|<=45 & |pitch|<=30", lambda m, t: abs(t[0]) <= 45 and abs(t[1]) <= 30),
                        ("|yaw| 46-69", lambda m, t: 45 < abs(t[0]) < 70),
                        ("|yaw|>=70", lambda m, t: abs(t[0]) >= 70),
                        ("|pitch|>30", lambda m, t: abs(t[1]) > 30)]
        for sname, sub in subsets:
            part = [d for d in rows if sub(d[5], d[1])]
            if not part:
                continue
            print(f" {sname} ({len(part)})")
            est = {"solver (current)": [], "solver, pitch -3": [], "network": [], "combined": []}
            for _, truth, s, n, g, _m in part:
                if s is not None:
                    est["solver (current)"].append(pf.gap_deg((s["yaw"], s["pitch"], s["roll"]), truth))
                    est["solver, pitch -3"].append(pf.gap_deg((s["yaw"], s["pitch"] - pf.PITCH_BIAS, s["roll"]), truth))
                est["network"].append(pf.gap_deg(tuple(n), truth))
                f = combine(s, n, g, _m)
                est["combined"].append(pf.gap_deg((f["yaw"], f["pitch"], f["roll"]), truth))
            for k, v in est.items():
                print(line(k, v, len(part)))

    print("\n=== Does confidence rank error? (combined estimate) ===")
    for group in ("human", "render-heldout"):
        rows = [d for d in data if d[0] == group]
        conf, err, src = [], [], []
        for _, truth, s, n, g, _m in rows:
            f = combine(s, n, g, _m)
            conf.append(f["conf"]); src.append(f["source"])
            err.append(pf.gap_deg((f["yaw"], f["pitch"], f["roll"]), truth))
        conf, err, src = np.array(conf), np.array(err), np.array(src)
        print(f" {group}: sources {dict(zip(*np.unique(src, return_counts=True)))}")
        for lo, hi, label in ((80, 101, "high  >=80"), (60, 80, "medium 60-79"), (0, 60, "low   <60")):
            m = (conf >= lo) & (conf < hi)
            print(line(label, err[m]))
        # old confidence for comparison
        old, olderr = [], []
        for _, truth, s, n, g, _m in rows:
            if s is not None:
                old.append(pf.solver_score(s)[0]); olderr.append(pf.gap_deg((s["yaw"], s["pitch"], s["roll"]), truth))
        old, olderr = np.array(old), np.array(olderr)
        for lo, hi, label in ((80, 101, "OLD high  >=80"), (60, 80, "OLD medium 60-79"), (0, 60, "OLD low   <60")):
            m = (old >= lo) & (old < hi)
            print(line(label, olderr[m]))


if __name__ == "__main__":
    main()

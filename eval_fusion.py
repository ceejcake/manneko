"""Score the solver, the pose network and their combination on data neither was fitted to.

  * human labels (labels/labels.jsonl)        real drawings, 80 faces, never trained on
  * grid renders of held-out 3D models        exact angles, characters the network never saw
  * grid renders of the training 3D models    exact angles, seen characters (reported apart)

    python eval_fusion.py [--name v1]          # run with .venv-gpu
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import torch

import pose_fusion as pf
import pose_lab as pl
import pose_net as pn

ROOT = Path(__file__).resolve().parent


def solver_row(kp, shape):
    p = pl.solve(kp, shape)
    if p is None:
        return None
    import estimate_pose as ep
    pts = ep.semantic_points(kp, 0.3)
    hy, _ = ep.heuristic_angles(pts, pl.FITTED)
    return dict(yaw=p["yaw"], pitch=p["pitch"], roll=p["roll"], n_points=p["n_points"], rel_error=p["rel_error"],
                ambiguous=p["ambiguous"], heur_yaw="" if hy is None else hy, det_score=1.0)


def collect(model, device):
    """[(group, truth, solver_row, net_angles, flip_gap, meta)]"""
    out = []
    labels = pl.load_labels()
    crops, items = pn.load_human()
    rots, gaps = pn.predict(model, crops, device)
    net = pn.matrix_to_angles_np(rots)
    by_key = {it["key"]: (net[i], gaps[i]) for i, it in enumerate(items)}
    for it in labels:
        n, g = by_key[it["key"]]
        out.append(("human", it["truth"], solver_row(it["kps"][0], it["shape"]), n, float(g),
                    dict(edited=it["edited"], mode=it["mode"], key=it["key"])))
    for path in sorted((ROOT / "data/crops").glob("grid_*.npz")):
        name = path.stem[5:]
        if name == "Seed-san":
            continue     # its grid render is mis-framed (no eye bones); synthetic set is fine
        z = np.load(path)
        lm = np.load(ROOT / "data/renders" / name / "landmarks_tta.npz")
        rots, gaps = pn.predict(model, z["crops"], device)
        net = pn.matrix_to_angles_np(rots)
        group = "render-heldout" if name in pn.HOLDOUT_MODELS else "render-seen"
        for i in range(len(net)):
            out.append((group, list(z["angles"][i]), solver_row(lm["kps"][i, 0], tuple(lm["shape"][i])), net[i],
                        float(gaps[i]), dict(set=name)))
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
    ap.add_argument("--name", default="v1")
    args = ap.parse_args()
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model = pn.load_model(args.name, device)
    data = collect(model, device)
    np.save(ROOT / "tools/scratch/fusion_eval.npy", np.array(data, dtype=object), allow_pickle=True)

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
                f = pf.fuse(s, n, g)
                est["combined"].append(pf.gap_deg((f["yaw"], f["pitch"], f["roll"]), truth))
            for k, v in est.items():
                print(line(k, v, len(part)))

    print("\n=== Does confidence rank error? (combined estimate) ===")
    for group in ("human", "render-heldout"):
        rows = [d for d in data if d[0] == group]
        conf, err, src = [], [], []
        for _, truth, s, n, g, _m in rows:
            f = pf.fuse(s, n, g)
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

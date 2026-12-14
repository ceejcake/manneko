"""Learn the 3D head template (estimate_pose.DEFAULT_TEMPLATE) from the measured faces.

Rigid structure from motion: thousands of anime faces are assumed to share one
rigid 11-point head shape. We re-detect landmarks on confident faces from data/final.csv,
then jointly fit that shared template and one pose per face (bundle adjustment with
scipy.optimize.least_squares, confidence-weighted, Huber loss). Poses are re-initialised
with estimate_pose.solve_pose under the current template between rounds, until the
validation error stops improving.

Constraints / gauge:
  * left-right symmetry: mirror pairs share |x|, y, z; nose, mouth_c, chin have x = 0
  * scale: eye-centre distance = 1 (eye centres at x = +-0.5)
  * translation: the eye-centre midpoint stays where DEFAULT_TEMPLATE puts it
  * pitch: a global tilt of the template about x would just shift every pitch, and no
    reprojection error can see it. We pin it by keeping the eye-midpoint -> mouth-corner
    midpoint direction at the default template's tilt, so "pitch 0" means the same
    thing for both templates.

Outputs a JSON usable with `estimate_pose.py --template`, and prints before/after
validation error and yaw/pitch histograms. Does not touch data/final.csv or data/pose/.

Usage:
    python -m manneko.pose.fit_template                       # ~3000 faces, writes data/template_fitted.json
    python -m manneko.pose.fit_template --limit 500           # quick run
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation

from manneko.pose import estimate_pose as ep

NAMES = list(ep.DEFAULT_TEMPLATE)            # 11 points, fixed order
IDX = {n: i for i, n in enumerate(NAMES)}
PAIRS = [("eye_l_outer", "eye_r_outer"), ("eye_l_inner", "eye_r_inner"),
         ("brow_l", "brow_r"), ("mouth_l", "mouth_r")]
CENTRE = ["nose", "mouth_c", "chin"]

_D = {k: np.array(v, dtype=np.float64) for k, v in ep.DEFAULT_TEMPLATE.items()}
EYE_MID = (_D["eye_l_outer"] + _D["eye_l_inner"] + _D["eye_r_outer"] + _D["eye_r_inner"]) / 4
EYE_MID[0] = 0.0
MOUTH_MID = (_D["mouth_l"] + _D["mouth_r"]) / 2
# z change per unit y along the eye -> mouth line (the pitch gauge).
TILT = (MOUTH_MID[2] - EYE_MID[2]) / (MOUTH_MID[1] - EYE_MID[1])


# ---------------------------------------------------------------------------
# Template parametrisation (14 free numbers)
#   eye_r_outer x,y,z (inner derived) | brow_r x,y,z | mouth_r x,y (z from tilt)
#   nose y,z | mouth_c y,z | chin y,z
# ---------------------------------------------------------------------------

def template_from_params(p: np.ndarray) -> np.ndarray:
    eo = p[0:3]
    # eye centre x = 0.5 (eye distance 1); eye-centre midpoint y/z fixed at the default's.
    ei = np.array([1.0 - eo[0], 2 * EYE_MID[1] - eo[1], 2 * EYE_MID[2] - eo[2]])
    brow = p[3:6]
    mx, my = p[6], p[7]
    mouth = np.array([mx, my, EYE_MID[2] + TILT * (my - EYE_MID[1])])
    T = np.zeros((len(NAMES), 3))
    for (l, r), v in zip(PAIRS, (eo, ei, brow, mouth)):
        T[IDX[r]] = v
        T[IDX[l]] = v * [-1, 1, 1]
    for k, name in enumerate(CENTRE):
        T[IDX[name]] = [0.0, p[8 + 2 * k], p[9 + 2 * k]]
    return T


def params_from_template(t: dict) -> np.ndarray:
    """Symmetrise a template dict and project it onto the parametrisation."""
    a = {k: np.array(v, dtype=np.float64) for k, v in t.items()}
    def sym(l, r):
        return (a[r] * [1, 1, 1] + a[l] * [-1, 1, 1]) / 2
    eo = sym("eye_l_outer", "eye_r_outer")
    ei = sym("eye_l_inner", "eye_r_inner")
    s = 0.5 / ((eo[0] + ei[0]) / 2)        # rescale to eye distance 1
    eo = eo * s
    brow = sym("brow_l", "brow_r") * s
    mouth = sym("mouth_l", "mouth_r") * s
    out = [*eo, *brow, mouth[0], mouth[1]]
    for name in CENTRE:
        out += [a[name][1] * s, a[name][2] * s]
    return np.array(out)


def template_dict(T: np.ndarray) -> dict:
    return {n: tuple(round(float(v), 4) for v in T[i]) for i, n in enumerate(NAMES)}


# ---------------------------------------------------------------------------
# Face selection and landmark detection
# ---------------------------------------------------------------------------

def select_faces(final_csv: Path, results_csv: Path, n: int, yaw_bin: float,
                 err_quantile: float, min_det: float, seed: int) -> pd.DataFrame:
    df = pd.read_csv(final_csv)
    if results_csv.exists():
        r = pd.read_csv(results_csv, usecols=["image", "face", "ambiguous"])
        r["ambiguous"] = r["ambiguous"].astype(str) == "True"
        df = df.merge(r.rename(columns={"image": "file"}), on=["file", "face"], how="left")
        df = df[df["ambiguous"] != True]  # noqa: E712 (NaN = unknown, keep)
    df = df[(df["det_score"] >= min_det) & (df["fit_error"] <= df["fit_error"].quantile(err_quantile))]
    df = df[df["yaw"].abs() <= 75]
    # Spread across yaw: equal quota per bin, leftovers go to the fuller bins.
    df = df.assign(_bin=np.floor(df["yaw"] / yaw_bin).astype(int))
    rng = np.random.default_rng(seed)
    df = df.iloc[rng.permutation(len(df))]
    groups = {b: g for b, g in df.groupby("_bin")}
    picked, quota = [], n
    remaining = dict(groups)
    while quota > 0 and remaining:
        per = max(1, quota // len(remaining))
        nxt = {}
        for b, g in remaining.items():
            take = g.iloc[:per]
            picked.append(take)
            quota -= len(take)
            if len(g) > per:
                nxt[b] = g.iloc[per:]
            if quota <= 0:
                break
        remaining = nxt
    return pd.concat(picked).iloc[:n].drop(columns="_bin").reset_index(drop=True)


def _iou(a, b) -> float:
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def _detect_job(job: tuple[str, str, list[float]]):
    """Worker: detect faces, return the keypoints of the one matching the stored bbox."""
    key, path, bbox = job
    img = ep.read_image(Path(path))
    if img is None:
        return key, None, None
    faces = ep._WORKER["detector"](img)
    best = max(faces, key=lambda f: _iou(f["bbox"][:4], bbox), default=None)
    if best is None or _iou(best["bbox"][:4], bbox) < 0.5:
        return key, None, img.shape[:2]
    return key, np.asarray(best["keypoints"], dtype=np.float32), img.shape[:2]


def detect_landmarks(faces: pd.DataFrame, images_dir: Path, cache: Path, device: str,
                     workers: int, detector: str) -> dict:
    """{key: (kps[28,3], (h, w))}, cached in an npz so reruns skip the detector."""
    store: dict = {}
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        store = z["store"].item()
    keys = [f"{r.file}#{r.face}" for r in faces.itertuples()]
    todo = [(k, str(images_dir / r.file), [float(v) for v in r.bbox.split()])
            for k, r in zip(keys, faces.itertuples()) if k not in store]
    print(f"Landmarks: {len(keys) - len(todo):,} cached, {len(todo):,} to detect", flush=True)
    if todo:
        import multiprocessing as mp
        cache.parent.mkdir(parents=True, exist_ok=True)
        workers = max(1, min(workers, len(todo)))
        init_args = (detector, device, 2, {}, {})
        if workers == 1:
            ep._init_worker(*init_args)
            results = map(_detect_job, todo)
            pool = None
        else:
            pool = mp.get_context("spawn").Pool(workers, initializer=ep._init_worker, initargs=init_args)
            results = pool.imap_unordered(_detect_job, todo, chunksize=4)
        start = time.time()
        try:
            for n, (key, kps, shape) in enumerate(results, 1):
                store[key] = (kps, shape)
                if n % 100 == 0 or n == len(todo):
                    rate = n / (time.time() - start)
                    print(f"  {n}/{len(todo)}  {rate:.1f} img/s", flush=True)
                if n % 1000 == 0:
                    np.savez(cache, store=np.array(store, dtype=object))
        finally:
            if pool is not None:
                pool.terminate()
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, store=np.array(store, dtype=object))
    return {k: store[k] for k in keys if k in store and store[k][0] is not None}


# ---------------------------------------------------------------------------
# Observations
# ---------------------------------------------------------------------------

class Obs:
    """Per-face arrays: normalised image coords, weights, scale, camera."""

    def __init__(self, items: list[tuple[str, np.ndarray, tuple]], min_score: float, focal_scale: float):
        self.keys, self.pts, self.K = [], [], []
        uv, w, f_over_s = [], [], []
        for key, kps, (h, wd) in items:
            pts = ep.semantic_points(kps, min_score)
            if sum(n in pts for n in NAMES) < 8 or not all(
                    n in pts for n in ("eye_l_outer", "eye_l_inner", "eye_r_outer", "eye_r_inner")):
                continue
            K = ep.camera_matrix(wd, h, focal_scale)
            o = np.zeros((len(NAMES), 2))
            c = np.zeros(len(NAMES))
            for n, (xy, s) in pts.items():
                if n in IDX:
                    o[IDX[n]] = (xy - K[:2, 2]) / K[0, 0]
                    c[IDX[n]] = s
            el = (pts["eye_l_outer"][0] + pts["eye_l_inner"][0]) / 2
            er = (pts["eye_r_outer"][0] + pts["eye_r_inner"][0]) / 2
            scale_px = max(float(np.linalg.norm(er - el)), 1e-6)
            self.keys.append(key)
            self.pts.append(pts)
            self.K.append(K)
            uv.append(o)
            w.append(c)
            f_over_s.append(K[0, 0] / scale_px)
        self.uv = np.array(uv)             # (F, 11, 2)
        self.w = np.array(w)               # (F, 11) confidence, 0 = missing
        self.fs = np.array(f_over_s)       # (F,) normalised -> eye-distance units
        self.n = len(self.keys)

    def subset(self, idx) -> "Obs":
        o = object.__new__(Obs)
        o.keys = [self.keys[i] for i in idx]
        o.pts = [self.pts[i] for i in idx]
        o.K = [self.K[i] for i in idx]
        o.uv, o.w, o.fs, o.n = self.uv[idx], self.w[idx], self.fs[idx], len(idx)
        return o


def solve_all(obs: Obs, T: np.ndarray):
    """solvePnP every face with the template; returns (rvecs, tvecs, rel_errors, angles, ok)."""
    tmpl = template_dict(T)
    R, t, err, ang, ok = [], [], [], [], []
    for pts, K in zip(obs.pts, obs.K):
        pose = ep.solve_pose(pts, tmpl, K)
        if pose is None:
            R.append(np.zeros(3)); t.append(np.array([0, 0, 5.0])); err.append(np.nan)
            ang.append((np.nan,) * 3); ok.append(False)
            continue
        R.append(pose["rvec"].ravel())
        # Work in normalised camera coords: tvec scaled by 1/f has no effect on X/Z.
        t.append(pose["tvec"].ravel())
        err.append(pose["rel_error"])
        ang.append((pose["yaw"], pose["pitch"], pose["roll"]))
        ok.append(True)
    # Normalised coords use u = (x - cx) / f, which matches projecting with K, so tvec as-is works.
    return np.array(R), np.array(t), np.array(err), np.array(ang), np.array(ok)


# ---------------------------------------------------------------------------
# Bundle adjustment
# ---------------------------------------------------------------------------

def _rodrigues(r: np.ndarray) -> np.ndarray:
    return Rotation.from_rotvec(r).as_matrix()


def ba_residuals(x, obs: Obs, n_tp: int):
    T = template_from_params(x[:n_tp])
    poses = x[n_tp:].reshape(obs.n, 6)
    Rm = _rodrigues(poses[:, :3])                          # (F, 3, 3)
    cam = np.einsum("fij,pj->fpi", Rm, T) + poses[:, None, 3:]
    z = np.maximum(cam[..., 2:], 1e-6)
    proj = cam[..., :2] / z
    res = (proj - obs.uv) * obs.fs[:, None, None] * np.sqrt(obs.w)[..., None]
    return res.ravel()


def ba_sparsity(F: int, n_tp: int, P: int):
    m = F * P * 2
    A = lil_matrix((m, n_tp + 6 * F), dtype=np.int8)
    A[:, :n_tp] = 1
    for f in range(F):
        A[f * P * 2:(f + 1) * P * 2, n_tp + 6 * f:n_tp + 6 * f + 6] = 1
    return A


def bundle_adjust(obs: Obs, p0: np.ndarray, rvecs, tvecs, huber: float, max_nfev: int):
    n_tp = len(p0)
    x0 = np.concatenate([p0, np.hstack([rvecs, tvecs]).ravel()])
    sol = least_squares(ba_residuals, x0, args=(obs, n_tp), jac_sparsity=ba_sparsity(obs.n, n_tp, len(NAMES)),
                        loss="huber", f_scale=huber, x_scale="jac", method="trf",
                        max_nfev=max_nfev, verbose=0)
    return sol.x[:n_tp], sol


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def histogram_table(title: str, a: np.ndarray, b: np.ndarray, lo=-90, hi=90, step=15) -> str:
    edges = np.arange(lo, hi + step, step)
    ha, _ = np.histogram(a[~np.isnan(a)], edges)
    hb, _ = np.histogram(b[~np.isnan(b)], edges)
    top = max(ha.max(), hb.max(), 1)
    lines = [title, f"  {'bin':>11}  {'default':>7}  {'':25s}  {'fitted':>7}"]
    for i in range(len(edges) - 1):
        bar_a = "#" * round(25 * ha[i] / top)
        bar_b = "#" * round(25 * hb[i] / top)
        lines.append(f"  [{edges[i]:+4d},{edges[i + 1]:+4d})  {ha[i]:7d}  {bar_a:25s}  {hb[i]:7d}  {bar_b}")
    return "\n".join(lines)


def describe(name: str, ang: np.ndarray, err: np.ndarray) -> str:
    m = ~np.isnan(err)
    return (f"  {name:8s} mean rel_error {np.nanmean(err):.4f}  median {np.nanmedian(err):.4f}  "
            f"| pitch mean {np.nanmean(ang[m, 1]):+.1f} sd {np.nanstd(ang[m, 1]):.1f}  "
            f"|pitch|<15: {np.mean(np.abs(ang[m, 1]) < 15) * 100:.0f}%  "
            f"| yaw sd {np.nanstd(ang[m, 0]):.1f}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--final", type=Path, default=Path("data/final.csv"))
    ap.add_argument("--results", type=Path, default=Path("data/pose/results.csv"),
                    help="read-only; used for the 'ambiguous' flag")
    ap.add_argument("--images", type=Path, default=Path("data/images"))
    ap.add_argument("-o", "--out", type=Path, default=Path("data/template_fitted.json"))
    ap.add_argument("--cache", type=Path, default=Path("data/template_fit/landmarks.npz"))
    ap.add_argument("--init", type=Path, help="start from this template JSON instead of the default")
    ap.add_argument("--limit", type=int, default=3000, help="number of faces to use")
    ap.add_argument("--val-frac", type=float, default=0.25)
    ap.add_argument("--yaw-bin", type=float, default=10.0)
    ap.add_argument("--err-quantile", type=float, default=0.6,
                    help="keep faces whose fit_error is below this quantile")
    ap.add_argument("--min-det", type=float, default=0.95)
    ap.add_argument("--min-score", type=float, default=0.3, help="minimum landmark confidence")
    ap.add_argument("--focal-scale", type=float, default=3.0)
    ap.add_argument("--huber", type=float, default=0.05, help="Huber threshold in eye-distance units")
    ap.add_argument("--rounds", type=int, default=20)
    ap.add_argument("--tol", type=float, default=1e-4, help="stop when val error improves less than this")
    ap.add_argument("--detector", default="yolov3", choices=["yolov3", "faster-rcnn"])
    ap.add_argument("--device", default=None)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    sys.stdout.reconfigure(errors="replace")

    if args.device is None:
        import torch
        args.device = "cuda:0" if torch.cuda.is_available() else "cpu"

    faces = select_faces(args.final, args.results, args.limit, args.yaw_bin, args.err_quantile,
                         args.min_det, args.seed)
    print(f"Selected {len(faces):,} faces from {args.final} "
          f"(yaw range {faces.yaw.min():+.0f}..{faces.yaw.max():+.0f})")
    lm = detect_landmarks(faces, args.images, args.cache, args.device, args.workers, args.detector)
    keys = [f"{r.file}#{r.face}" for r in faces.itertuples()]
    obs = Obs([(k, *lm[k]) for k in keys if k in lm], args.min_score, args.focal_scale)
    print(f"{obs.n:,} faces with usable landmarks")
    if obs.n < 50:
        raise SystemExit("Too few faces to fit a template.")

    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(obs.n)
    n_val = max(20, int(obs.n * args.val_frac))
    val, train = obs.subset(perm[:n_val]), obs.subset(perm[n_val:])
    print(f"train {train.n:,} / validation {val.n:,}\n")

    init = ep.DEFAULT_TEMPLATE
    if args.init:
        init = dict(init) | {k: tuple(v) for k, v in json.loads(args.init.read_text()).items()}
    T_default = np.array([ep.DEFAULT_TEMPLATE[n] for n in NAMES], dtype=np.float64)
    p = params_from_template(init)

    _, _, val_err0, val_ang0, _ = solve_all(val, T_default)
    _, _, val_err_sym, _, _ = solve_all(val, template_from_params(p))
    print(f"round 0: val rel_error {np.nanmean(val_err0):.4f} (default)  "
          f"{np.nanmean(val_err_sym):.4f} (default, symmetrised)")

    best_p, best_val = p.copy(), np.nanmean(val_err_sym)
    for rnd in range(1, args.rounds + 1):
        t0 = time.time()
        T = template_from_params(p)
        rv, tv, _, _, ok = solve_all(train, T)      # (re)initialise poses
        sub = train.subset(np.flatnonzero(ok))
        p, sol = bundle_adjust(sub, p, rv[ok], tv[ok], args.huber, max_nfev=100)
        _, _, val_err, _, _ = solve_all(val, template_from_params(p))
        v = np.nanmean(val_err)
        print(f"round {rnd}: train cost {sol.cost / sub.n:.5f}/face, val rel_error {v:.4f}  "
              f"({time.time() - t0:.0f}s, {sol.nfev} evals)", flush=True)
        if v < best_val - args.tol:
            best_p, best_val = p.copy(), v
        else:
            if v < best_val:
                best_p, best_val = p.copy(), v
            break

    T_fit = template_from_params(best_p)
    fitted = template_dict(T_fit)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({k: list(v) for k, v in fitted.items()}, indent=2))

    _, _, val_err1, val_ang1, _ = solve_all(val, T_fit)
    print(f"\nWrote {args.out}\n")
    print(f"{'point':12s} {'default':>24s}   {'fitted':>24s}")
    for n in NAMES:
        d, f = ep.DEFAULT_TEMPLATE[n], fitted[n]
        print(f"{n:12s} ({d[0]:+.2f} {d[1]:+.2f} {d[2]:+.2f})   ({f[0]:+.2f} {f[1]:+.2f} {f[2]:+.2f})")

    print(f"\nValidation ({val.n} faces):")
    print(describe("default", val_ang0, val_err0))
    print(describe("fitted", val_ang1, val_err1))
    print()
    print(histogram_table("Pitch (validation)", val_ang0[:, 1], val_ang1[:, 1]))
    print()
    print(histogram_table("Yaw (validation)", val_ang0[:, 0], val_ang1[:, 0]))
    print(f"\nNext: python -m manneko.pose.estimate_pose data/images -o data/pose_fitted --no-overlays --template {args.out}")


if __name__ == "__main__":
    main()

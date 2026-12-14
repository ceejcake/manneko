"""Measure estimate_pose.py accuracy on rendered heads with known angles (see render_heads.py).

For every render set (a folder with labels.csv), detects landmarks once, solves the pose
with each template, and prints:
  - mean absolute error per axis (yaw / pitch / roll) and the mean rotation error,
  - bias = mean signed error (estimate - truth); the pitch bias is the pitch-zero offset,
  - errors by true-yaw bin.

    python -m manneko.eval.eval_renders                                  # every set in data/renders/
    python -m manneko.eval.eval_renders data/renders/AvatarSample_A --template my_template.json

Landmarks are cached in <set>/landmarks.npz; per-frame results go to <set>/eval.csv.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

from manneko.pose.estimate_pose import (DEFAULT_TEMPLATE, angles_to_rotation, camera_matrix, read_image,
                                        semantic_points, solve_pose)

AXES = ("yaw", "pitch", "roll")


def load_template(path: Path | None) -> dict:
    t = dict(DEFAULT_TEMPLATE)
    if path is not None:
        t.update({k: tuple(v) for k, v in json.loads(path.read_text()).items()})
    return t


def read_labels(folder: Path) -> list[dict]:
    with open(folder / "labels.csv", encoding="utf-8") as fh:
        return [{"file": r["file"], **{a: float(r[a]) for a in AXES}} for r in csv.DictReader(fh)]


def detect(folder: Path, labels: list[dict], args) -> dict[str, np.ndarray]:
    """file -> 28x3 keypoints of the most confident face (cached in landmarks.npz)."""
    cache = folder / "landmarks.npz"
    key = f"{args.detector}|{args.min_face_score}"
    found: dict[str, np.ndarray] = {}
    if cache.exists() and not args.redetect:
        data = np.load(cache, allow_pickle=False)
        if str(data["key"]) == key:
            found = {f: data[f"kp_{i}"] for i, f in enumerate(data["files"]) if data[f"kp_{i}"].size}
            missing = [r["file"] for r in labels if r["file"] not in set(data["files"])]
            if not missing:
                return found
    import torch
    from anime_face_detector import create_detector

    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Detecting landmarks on {device} in {folder.name} ...", flush=True)
    detector = create_detector(args.detector, device=device)
    files = [r["file"] for r in labels]
    kps = []
    for n, f in enumerate(files, 1):
        img = read_image(folder / f)
        faces = [x for x in detector(img) if x["bbox"][4] >= args.min_face_score] if img is not None else []
        best = max(faces, key=lambda x: x["bbox"][4]) if faces else None
        kps.append(best["keypoints"] if best is not None else np.zeros((0, 3)))
        if best is not None:
            found[f] = best["keypoints"]
        if n % 25 == 0 or n == len(files):
            print(f"  {n}/{len(files)}", flush=True)
    np.savez(cache, key=key, files=np.array(files), **{f"kp_{i}": k for i, k in enumerate(kps)})
    return found


def rotation_error(a: dict, b: dict) -> float:
    """Angle in degrees of the rotation between two (yaw, pitch, roll) poses."""
    r = angles_to_rotation(a["yaw"], a["pitch"], a["roll"]).T @ angles_to_rotation(b["yaw"], b["pitch"], b["roll"])
    return math.degrees(math.acos(np.clip((np.trace(r) - 1) / 2, -1, 1)))


def summarize(rows: list[dict], n_frames: int, name: str) -> str:
    ok = [r for r in rows if r["solved"]]
    lines = [f"  {name}: pose for {len(ok)}/{n_frames} frames"]
    if not ok:
        return lines[0]
    err = {a: np.array([r[f"{a}_est"] - r[a] for r in ok]) for a in AXES}
    rot = np.array([r["rot_err"] for r in ok])
    lines.append("            yaw   pitch   roll   rotation")
    lines.append("    MAE  " + "".join(f"{np.abs(err[a]).mean():7.1f}" for a in AXES) + f"{rot.mean():9.1f}")
    lines.append("    median" + "".join(f"{np.median(np.abs(err[a])):6.1f} " for a in AXES) + f"{np.median(rot):8.1f}")
    lines.append("    bias " + "".join(f"{err[a].mean():+7.1f}" for a in AXES)
                 + "            <- pitch bias = pitch-zero offset")
    # Bias vs pitch slope: does the estimate under- or over-shoot pitch?
    tp = np.array([r["pitch"] for r in ok])
    ep = np.array([r["pitch_est"] for r in ok])
    if np.ptp(tp) > 0:
        slope, icpt = np.polyfit(tp, ep, 1)
        lines.append(f"    pitch fit: est = {slope:.2f} * true {icpt:+.1f}   "
                     f"(slope < 1 means pitch is underestimated)")
    return "\n".join(lines)


def by_bin(rows_by_t: dict[str, list[dict]], axis: str, step: float) -> str:
    names = list(rows_by_t)
    head = f"  true {axis:<5}  n  | " + " | ".join(f"{n[:22]:^22}" for n in names)
    sub = "               | " + " | ".join(f"{'yaw':>5} {'pitch':>5} {'roll':>4} {'pbias':>5}" for _ in names)
    out = [head, sub]
    bins = sorted({round(r[axis] / step) * step for r in next(iter(rows_by_t.values()))})
    for b in bins:
        cells, n = [], 0
        for name in names:
            sel = [r for r in rows_by_t[name] if round(r[axis] / step) * step == b and r["solved"]]
            n = max(n, len(sel))
            if sel:
                e = {a: np.array([r[f"{a}_est"] - r[a] for r in sel]) for a in AXES}
                cells.append(f"{np.abs(e['yaw']).mean():5.1f} {np.abs(e['pitch']).mean():5.1f} "
                             f"{np.abs(e['roll']).mean():4.1f} {e['pitch'].mean():+5.1f}")
            else:
                cells.append(f"{'-':^22}")
        out.append(f"  {b:+7.0f} {n:4d}  | " + " | ".join(cells))
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sets", nargs="*", type=Path, help="render folders (default: every data/renders/*)")
    ap.add_argument("--template", type=Path, action="append", default=[], help="extra template JSON (repeatable)")
    ap.add_argument("--fitted", type=Path, default=Path("data/template_fitted.json"))
    ap.add_argument("--detector", default="yolov3", choices=["yolov3", "faster-rcnn"])
    ap.add_argument("--device", default=None)
    ap.add_argument("--min-score", type=float, default=0.3, help="minimum landmark confidence")
    ap.add_argument("--min-face-score", type=float, default=0.5)
    ap.add_argument("--focal-scale", type=float, default=3.0)
    ap.add_argument("--bin", type=float, default=15.0, help="yaw/pitch bin width for the tables")
    ap.add_argument("--compare-adaptive", action="store_true", help="also score compact-face adjustment")
    ap.add_argument("--compare-robust", action="store_true", help="also score robust variants")
    ap.add_argument("--compare-weighted", action="store_true", help="also score confidence-weighted solves")
    ap.add_argument("--redetect", action="store_true", help="ignore cached landmarks")
    ap.add_argument("--include-flagged", action="store_true",
                    help="keep sets that fail the health check in the all-models summary")
    args = ap.parse_args()
    sys.stdout.reconfigure(errors="replace")

    templates = {"default": load_template(None)}
    if args.fitted.exists():
        templates["fitted"] = load_template(args.fitted)
    for p in args.template:
        templates[p.stem] = load_template(p)

    variants = {name: (template, False) for name, template in templates.items()}
    if args.compare_weighted:
        variants.update({name + "-weighted": (template, True) for name, template in templates.items()})

    variants = {name: (*params, False) for name, params in variants.items()}
    if args.compare_robust:
        variants.update({name + "-robust": (template, weighted, True)
                         for name, (template, weighted, _) in variants.items()})

    variants = {name: (*params, False) for name, params in variants.items()}
    if args.compare_adaptive:
        variants.update({name + "-adaptive": (template, False, False, True)
                         for name, template in templates.items()})

    # The placeholder head is built from the default template, so it is left out unless named.
    sets = args.sets or sorted(p.parent for p in Path("data/renders").glob("*/labels.csv")
                               if p.parent.name != "placeholder")
    if not sets:
        raise SystemExit("No render sets found (folders with labels.csv). Run blender/render_all.py (or blender/render_heads.py in Blender) first.")

    all_rows: dict[str, dict[str, list[dict]]] = {}
    health: dict[str, list[str]] = {}
    for folder in sets:
        labels = read_labels(folder)
        kps = detect(folder, labels, args)
        rows_by_t: dict[str, list[dict]] = {}
        for tname, (template, weighted, robust, adaptive) in variants.items():
            rows = []
            for lab in labels:
                row = dict(lab, template=tname, solved=False, set=folder.name)
                kp = kps.get(lab["file"])
                if kp is not None:
                    img = read_image(folder / lab["file"])
                    K = camera_matrix(img.shape[1], img.shape[0], args.focal_scale)
                    pose = solve_pose(semantic_points(kp, args.min_score), template, K, weighted=weighted, robust=robust, adaptive=adaptive)
                    if pose is not None:
                        row.update(solved=True, rel_error=pose["rel_error"], ambiguous=pose["ambiguous"],
                                   **{f"{a}_est": pose[a] for a in AXES})
                        row["rot_err"] = rotation_error(lab, {a: pose[a] for a in AXES})
                rows.append(row)
            rows_by_t[tname] = rows
        all_rows[folder.name] = rows_by_t

        print(f"\n=== {folder.name}: {len(labels)} frames, face found in {len(kps)} ===")
        for tname, rows in rows_by_t.items():
            print(summarize(rows, len(labels), tname))
        print("\nMean absolute error by true yaw (pbias = mean signed pitch error):")
        print(by_bin(rows_by_t, "yaw", args.bin))
        print("\nBy true pitch:")
        print(by_bin(rows_by_t, "pitch", args.bin))

        health[folder.name] = health_check(rows_by_t["default"])
        if health[folder.name]:
            print("\nHEALTH CHECK FAILED - this render set may be broken, look at its check/ frames:")
            for w in health[folder.name]:
                print(f"  ! {w}")
        else:
            print("\nHealth check: ok")

        fields = ["file", "template", "yaw", "pitch", "roll", "solved", "yaw_est", "pitch_est", "roll_est",
                  "rot_err", "rel_error", "ambiguous"]
        with open(folder / "eval.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore", restval="")
            w.writeheader()
            for rows in rows_by_t.values():
                for r in rows:
                    w.writerow({k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()})
        print(f"\nPer-frame results -> {folder / 'eval.csv'}")

    if len(sets) > 1:
        model_table(all_rows, health, list(variants))
        keep = [n for n in all_rows if args.include_flagged or not health[n]]
        dropped = [n for n in all_rows if n not in keep]
        pooled = {t: [r for n in keep for r in all_rows[n][t]] for t in variants}
        n_pooled = len(pooled["default"])
        print(f"\n=== ALL MODELS: {len(keep)} sets, {n_pooled} frames ===")
        if dropped:
            print(f"  left out (failed health check; --include-flagged keeps them): {', '.join(dropped)}")
        for tname, rows in pooled.items():
            print(summarize(rows, n_pooled, tname))
        print("\nMean absolute error by true yaw (pbias = mean signed pitch error):")
        print(by_bin(pooled, "yaw", args.bin))


def health_check(rows: list[dict]) -> list[str]:
    """Signs that a render set is broken (not just hard), from the default-template results.

    These look at things any working render must get right regardless of template quality:
    near-frontal faces get detected, and the estimated yaw follows the true yaw.
    """
    warnings = []
    easy = [r for r in rows if abs(r["yaw"]) <= 30 and abs(r["pitch"]) <= 30 and r["roll"] == 0]
    if easy:
        rate = sum(r["solved"] for r in easy) / len(easy)
        if rate < 0.6:
            warnings.append(f"pose found for only {rate:.0%} of near-frontal frames (|yaw|,|pitch| <= 30); "
                            "face hidden, badly framed, or textures missing?")
    ok = [r for r in rows if r["solved"]]
    if len(ok) >= 8:
        # Near-profile frames (|yaw| > 60) sometimes come out mirrored even on good models,
        # so judge the yaw trend only where the detector is reliable.
        mid = [r for r in ok if abs(r["yaw"]) <= 60] or ok
        slope = np.polyfit([r["yaw"] for r in mid], [r["yaw_est"] for r in mid], 1)[0]
        if slope < 0.5:
            warnings.append(f"estimated yaw barely follows true yaw (slope {slope:.2f}, expect ~1); "
                            "model mirrored or facing the wrong way, or an eye hidden (hair, eyepatch)?")
        front = [r for r in ok if abs(r["yaw"]) <= 15 and abs(r["pitch"]) <= 15 and r["roll"] == 0]
        if front and np.median([r["rot_err"] for r in front]) > 30:
            warnings.append(f"near-frontal frames are off by {np.median([r['rot_err'] for r in front]):.0f} deg "
                            "(median); the rest pose may not face forward, or facial features are hidden")
        fit = float(np.median([r["rel_error"] for r in ok]))
        if fit > 0.15:
            warnings.append(f"landmarks fit the template poorly (median fit error {fit:.2f}); "
                            "detector may be latching onto something other than the face")
    else:
        warnings.append(f"pose found for only {len(ok)} frames")
    return warnings


def model_table(all_rows: dict, health: dict, tnames: list[str]) -> None:
    """One line per model, flagging models whose error is far from the others (robust z-score)."""
    t = "fitted" if "fitted" in tnames else tnames[0]
    stats = {}
    for name, by_t in all_rows.items():
        ok = [r for r in by_t[t] if r["solved"]]
        stats[name] = (len(ok), float(np.median([r["rot_err"] for r in ok])) if ok else float("nan"),
                       float(np.mean([r["pitch_est"] - r["pitch"] for r in ok])) if ok else float("nan"))
    errs = np.array([v[1] for v in stats.values() if not math.isnan(v[1])])
    med = float(np.median(errs)) if len(errs) else float("nan")
    mad = float(np.median(np.abs(errs - med))) * 1.4826 if len(errs) else 0.0
    print(f"\n=== Per model ({t} template) ===")
    print(f"  {'model':<28} {'posed':>5} {'med rot err':>11} {'pitch bias':>10}  status")
    for name, (n, err, pb) in stats.items():
        status = []
        if health[name]:
            status.append("BROKEN? (health check)")
        if len(errs) >= 3 and not math.isnan(err) and abs(err - med) > 3 * max(mad, 2.0):
            status.append(f"outlier vs other models (median {med:.1f}); look at it, but keep it if the renders look fine")
        print(f"  {name:<28} {n:5d} {err:11.1f} {pb:+10.1f}  {'; '.join(status) or 'ok'}")
    if len(errs) < 3:
        print("  (outlier check needs 3+ models)")

if __name__ == "__main__":
    main()

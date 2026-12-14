"""Optional v4 inference. Run python -m manneko.pose.pose_v4 to build a separate browser table."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from manneko.pose import pose_fusion as pf
from manneko import ROOT

CHECKPOINT = "v4_step3000"


def select_views(rotations, gaps):
    """Compare four views in the original frame. Keep the first unless isolated.

    A wrong upside-down estimate can agree with its mirror. Require a second
    orientation to support a replacement and a stable mirror prediction.
    """
    dot = np.einsum("anij,bnij->abn", rotations, rotations)
    distances = np.degrees(np.arccos(np.clip((dot - 1) / 2, -1, 1)))
    nearest = np.sort(distances, axis=1)[:, 1]
    cost = np.minimum(nearest, 40) + 2 * np.minimum(gaps, 30)
    best = cost.argmin(axis=0)
    i = np.arange(len(best))
    switch = ((nearest[0] > 15) & (nearest[best, i] < 15) & (gaps[best, i] < 9)
              & (cost[0] - cost[best, i] > 10))
    choice = np.where(switch, best, 0)
    return choice, nearest[choice, i]


def predict(model, crops, device, solvers):
    """Return angles, mirror gap, chosen CCW quarter turns, nearest view gap."""
    from manneko.pose import pose_net as pn

    r, w = pn.predict(model, crops, device)
    angles = pn.matrix_to_angles_np(r)
    turns = np.zeros(len(r), dtype=np.int8)
    support = np.full(len(r), np.nan)
    check = []
    for i, s in enumerate(solvers):
        if (w[i] >= 6 or abs(angles[i, 2]) >= 40 or not s or s["yaw"] in ("", None)
                or pf.gap_deg(pf.solver_angles(s), angles[i]) >= 25):
            check.append(i)
    if check:
        views, gaps = [r[check]], [w[check]]
        subset = crops[check]
        for k in (1, 2, 3):
            other, mirror = pn.predict(model, np.rot90(subset, k, axes=(1, 2)).copy(), device)
            # Image y points down. Undo np.rot90 with a clockwise camera rotation.
            views.append(Rotation.from_euler("z", 90*k, degrees=True).as_matrix() @ other)
            gaps.append(mirror)
        views, gaps = np.stack(views), np.stack(gaps)
        choice, support[check] = select_views(views, gaps)
        turns[check] = choice
        idx = choice, np.arange(len(check))
        angles[check] = pn.matrix_to_angles_np(views[idx])
        w[check] = gaps[idx]
    return angles, w, turns, support


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fusion-only", action="store_true",
                        help="recompute fusion from saved predictions without GPU inference")
    args = parser.parse_args()
    data = ROOT / "data"
    out = data / "pose_v4"
    out.mkdir(exist_ok=True)
    with open(data / "pose_fitted/results.csv", encoding="utf8") as fh:
        rows = list(csv.DictReader(fh))
    if args.fusion_only:
        with np.load(out / "predictions.npz") as cache:
            for field in ("image", "face", "bbox"):
                expected = [r[field].replace("\\", "/") for r in rows]
                if not np.array_equal(cache[field].astype(str), expected):
                    raise ValueError(f"Stale v4 predictions ({field}). Run full inference.")
            write_table(out, rows, cache["predictions"])
        return
    import torch
    from manneko.pose import pose_net as pn

    index = np.load(data / "crops/real_index.npz")
    crops = np.load(data / "crops/real.npy", mmap_mode="r")
    ids = {key: i for i, key in enumerate(zip(index["image"], index["face"], index["bbox"]))}
    order = np.array([ids[(r["image"].replace("\\", "/"), r["face"], r["bbox"])] for r in rows])
    if not index["ok"][order].all():
        raise ValueError("Missing real crops. Rebuild with python -m manneko.pose.pose_data real.")
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model = pn.load_model(CHECKPOINT, device)
    results = []
    for start in range(0, len(rows), 768):
        batch = slice(start, start + 768)
        a, w, turns, support = predict(model, crops[order[batch]], device, rows[batch])
        results.append(np.column_stack((a, w, turns, support)))
        print(f"{min(batch.stop, len(rows))}/{len(rows)} faces", flush=True)
    predictions = np.concatenate(results)
    np.savez_compressed(out / "predictions.npz", predictions=predictions,
                        image=index["image"][order], face=index["face"][order], bbox=index["bbox"][order])
    write_table(out, rows, predictions)


def write_table(out, rows, predictions):
    from manneko.pose.fuse_pose import EXTRA

    axes = ("yaw", "pitch", "roll")
    fields = list(rows[0]) + EXTRA + ["quarter_turns", "view_gap"]
    tmp = out / "results.csv.tmp"
    with tmp.open("w", newline="", encoding="utf8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for row, (y, p, r, gap, turns, support) in zip(rows, predictions, strict=True):
            net = (y, p, r)
            f = pf.fuse_v4(row, net, gap, float(row["det_score"] or 0), int(turns), support)
            result = dict(row, conf=f["conf"], source=f["source"], reasons="|".join(f["reasons"]),
                          gap=f["gap"], flip_gap=round(gap, 1), quarter_turns=int(turns),
                          view_gap=round(support, 1) if np.isfinite(support) else "")
            for axis, angle in zip(axes, net):
                result["solver_"+axis] = row[axis]
                result["net_"+axis] = round(angle, 1)
                result[axis] = round(f[axis], 1)
            writer.writerow(result)
    tmp.replace(out / "results.csv")


if __name__ == "__main__":
    main()

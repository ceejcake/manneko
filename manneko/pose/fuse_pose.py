"""Write the combined pose table the reference browser reads: data/pose_v2/results.csv.

Inputs (neither is modified):
    data/pose_fitted/results.csv     landmark solver, one row per detected face
    data/pose_net/library.npz        pose network predictions (pose_net.py predict)

The output keeps every row and column of the solver table, so anything that reads the old
file can read the new one. yaw/pitch/roll become the combined estimate (pose_fusion.fuse),
and these columns are added:
    conf, source (both | network | solver), gap (solver vs network, degrees), flip_gap,
    reasons, solver_yaw/pitch/roll, net_yaw/pitch/roll
and turn, after the solver columns, when the solver table has it.

    python -m manneko.pose.fuse_pose             # either environment; needs no GPU
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from manneko.pose import estimate_pose as ep
from manneko.pose import pose_fusion as pf
from manneko import ROOT

EXTRA = ["conf", "source", "gap", "flip_gap", "reasons", "solver_yaw", "solver_pitch", "solver_roll",
         "net_yaw", "net_pitch", "net_roll"]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=ROOT / "data")
    data = ap.parse_args(argv).data
    net = np.load(data / "pose_net/library.npz")
    index = {(str(f), str(a), str(b)): i for i, (f, a, b) in enumerate(zip(net["image"], net["face"], net["bbox"]))}
    with open(data / "pose_fitted/results.csv", encoding="utf8") as fh:
        reader = csv.DictReader(fh)
        rows = list(reader)
    # Faces found in a turned picture (estimate_pose --turns) keep their turn.
    turn = ["turn"] if "turn" in (reader.fieldnames or []) else []
    out_dir = data / "pose_v2"
    out_dir.mkdir(exist_ok=True)
    stats, confs = Counter(), []
    with open(out_dir / "results.csv", "w", newline="", encoding="utf8") as fh:
        writer = csv.DictWriter(fh, fieldnames=ep.RESULT_FIELDS + turn + EXTRA, extrasaction="ignore", restval="")
        writer.writeheader()
        for r in rows:
            i = index.get((r["image"].replace("\\", "/"), r["face"], r["bbox"]))
            n = tuple(net["angles"][i]) if i is not None else None
            wobble = float(net["flip_gap"][i]) if i is not None else None
            fused = pf.fuse(r, n, wobble, det_score=float(r["det_score"] or 0))
            row = dict(r)
            row.update(solver_yaw=r["yaw"], solver_pitch=r["pitch"], solver_roll=r["roll"])
            if n is not None:
                row.update(net_yaw=round(float(n[0]), 1), net_pitch=round(float(n[1]), 1),
                           net_roll=round(float(n[2]), 1), flip_gap=round(wobble, 1))
            if fused is None:
                stats["no pose"] += 1
            else:
                row.update(yaw=round(fused["yaw"], 1), pitch=round(fused["pitch"], 1), roll=round(fused["roll"], 1),
                           conf=fused["conf"], source=fused["source"], reasons="|".join(fused["reasons"]),
                           gap="" if fused["gap"] is None else fused["gap"])
                stats[fused["source"]] += 1
                confs.append(fused["conf"])
            writer.writerow(row)
    confs = np.array(confs)
    print(f"{len(rows):,} faces -> {out_dir / 'results.csv'}")
    print("  sources:", dict(stats))
    print(f"  confidence: high (>=80) {np.mean(confs >= 80) * 100:.0f}%, medium (60-79) "
          f"{np.mean((confs >= 60) & (confs < 80)) * 100:.0f}%, low {np.mean(confs < 60) * 100:.0f}%")


if __name__ == "__main__":
    sys.stdout.reconfigure(errors="replace")
    main()

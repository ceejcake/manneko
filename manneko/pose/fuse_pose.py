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

--calibrated builds a preview table in its own folder (yaw_calibration.PROFILES). --promote
makes a built preview the library's published table: it replaces pose_v2/results.csv, which
the browser and the public site read, and keeps the table it replaced beside it.

    python -m manneko.pose.fuse_pose --promote danbooru-multi --data data
    python -m manneko.pose.fuse_pose --promote hq-adaptive --data data_hq

A later run without --calibrated writes the plain combination to pose_v2 again: rebuild the
preview and promote it once more after a model change.
"""

from __future__ import annotations

import argparse
import csv
import shutil
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

from manneko.pose import estimate_pose as ep
from manneko.pose import pose_fusion as pf
from manneko.pose import yaw_calibration
from manneko import ROOT

EXTRA = ["conf", "source", "gap", "flip_gap", "reasons", "solver_yaw", "solver_pitch", "solver_roll",
         "net_yaw", "net_pitch", "net_roll"]


def promote(data: Path, name: str) -> bool:
    """Publish the preview `name` as data/pose_v2/results.csv. The preview must hold the same
    faces in the same order with the same columns, so everything that reads the published
    table keeps working. The table it replaces stays as results_before-<name>.csv (the first
    time only: a second promotion of a rebuilt preview keeps the original). True if it changed."""
    source = data / yaw_calibration.PROFILES[name].folder / "results.csv"
    target = data / "pose_v2" / "results.csv"
    if not source.is_file():
        raise FileNotFoundError(f"Build --calibrated {name} first. Missing {source}")
    if not target.is_file():
        raise FileNotFoundError(f"No published table to replace: {target}")

    def faces(path):
        with path.open(encoding="utf8", newline="") as fh:
            reader = csv.DictReader(fh)
            return reader.fieldnames, [(r["image"], r.get("face"), r.get("bbox")) for r in reader]
    if faces(source) != faces(target):
        raise ValueError(f"{source} and {target} do not list the same faces and columns: rebuild the preview")
    if source.read_bytes() == target.read_bytes():
        print(f"{target} is already the {name} table")
        return False
    backup = target.with_name(f"results_before-{name}.csv")
    if not backup.exists():
        shutil.copyfile(target, backup)
    with tempfile.TemporaryDirectory(dir=target.parent) as folder:
        tmp = Path(folder) / "results.csv"
        shutil.copyfile(source, tmp)
        tmp.replace(target)
    print(f"{name} -> {target} (the table it replaced: {backup.name})")
    return True


def reblend_library(data, profile):
    """Reuse the saved HQ views and their original agreement decisions, without a GPU pass."""
    from manneko.pipeline.hq import source_index

    sources = source_index(data)
    if not any(s in pf.HQ_SOLVER_SHARE for s in sources.values()):
        raise ValueError("HQ adaptive fusion needs Pixiv or osu! entries in sources.csv")
    baseline = data / yaw_calibration.PROFILES["hq-multi"].folder / "results.csv"
    output = data / profile.folder / "results.csv"
    if not baseline.is_file():
        raise FileNotFoundError(f"Build --calibrated hq-multi first. Missing {baseline}")
    output.parent.mkdir(exist_ok=True)
    axes = ("yaw", "pitch", "roll")
    counts = Counter()
    with tempfile.TemporaryDirectory(dir=output.parent) as folder:
        tmp = Path(folder) / "results.csv"
        with baseline.open(encoding="utf8", newline="") as src, tmp.open("w", encoding="utf8", newline="") as dst:
            reader = csv.DictReader(src)
            writer = csv.DictWriter(dst, fieldnames=reader.fieldnames)
            writer.writeheader()
            for row in reader:
                origin = sources.get(Path(row["image"]).stem)
                if row["source"] == "both" and origin in pf.HQ_SOLVER_SHARE:
                    solver = dict(row, **{k: row["solver_" + k] for k in axes})
                    net = tuple(float(row["net_" + k]) for k in axes)
                    score, _ = pf.solver_score(solver)
                    angles, row["source"] = pf.adaptive_blend(pf.solver_angles(solver), net, score, origin)
                    row.update({k: round(v, 1) for k, v in zip(axes, angles)})
                    counts[origin] += 1
                writer.writerow(row)
        tmp.replace(output)
    print(f"Reweighted blends {dict(counts)} -> {output}")


def refine_library(data, net, model, device, *, strategy):
    """Re-read the original crops in bounded chunks, preserving the cached prediction order."""
    from manneko.pose import pose_net as pn

    crops = np.load(data / "crops/real.npy", mmap_mode="r")
    with np.load(data / "crops/real_index.npz") as idx:
        for field in ("image", "face", "bbox"):
            if not np.array_equal(idx[field], net[field]):
                raise ValueError(f"Crop index and prediction cache differ in {field}")
        turns = idx.get("turn")
        if len(crops) != len(idx["image"]) or not idx["ok"].all():
            raise ValueError("Incomplete library crops. Rebuild with pose_data real.")
    raw, gaps = net["rot"], net["flip_gap"]
    out = np.empty_like(raw)
    for start in range(0, len(crops), 960):
        part = slice(start, start + 960)
        out[part] = pn.refine_views(model, crops[part], device, raw[part], gaps[part],
                                    turn_deg=None if turns is None else turns[part], strategy=strategy)
        print(f"Extra views: {min(part.stop, len(crops)):,}/{len(crops):,}", flush=True)
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=ROOT / "data")
    ap.add_argument("--crops-data", type=Path, help="library directory with the original crops for extra views")
    ap.add_argument("--calibrated", nargs="?", const="shared", choices=yaw_calibration.PROFILES,
                    help="build a separate preview from cached pose_net_hq predictions and hq calibrate")
    ap.add_argument("--promote", choices=yaw_calibration.PROFILES,
                    help="publish a built preview: replace pose_v2/results.csv with it")
    args = ap.parse_args(argv)
    data = args.data
    if args.promote:
        if args.calibrated:
            ap.error("--promote publishes a preview that is already built; run --calibrated first")
        promote(data, args.promote)
        return
    profile = yaw_calibration.PROFILES.get(args.calibrated)
    if profile and profile.adaptive_fusion:
        reblend_library(data, profile)
        return
    with np.load(data / "pose_net/library.npz") as net:
        angles, gaps = net["angles"], net["flip_gap"]
        agreement = net.get("agreement_angles")
        if profile:
            import torch
            from manneko.pipeline.hq import PROMOTED
            from manneko.pose import pose_net as pn
            if agreement is not None or ("checkpoint" in net and str(net["checkpoint"]) != PROMOTED):
                ap.error(f"Calibrated preview requires cached predictions from {PROMOTED}")
            if "checkpoint" not in net:
                print(f"Legacy prediction cache: assuming it was made with {PROMOTED}.")
            agreement = angles if profile.raw_agreement else None
            if profile.multiview:
                device = "cuda:0" if torch.cuda.is_available() else "cpu"
                model = pn.load_model(profile.checkpoint, device)
                strength = model.yaw_strength
                if not profile.raw_agreement:
                    agreement = pn.matrix_to_angles_np(yaw_calibration.correct(net["rot"], strength, profile))
                rotations = refine_library(args.crops_data or data, net, model, device, strategy=profile.multiview)
            else:
                strength = torch.load(pn.OUT / f"{profile.checkpoint}.pt", map_location="cpu")["yaw_strength"]
                rotations = net["rot"]
            angles = pn.matrix_to_angles_np(yaw_calibration.correct(rotations, strength, profile))
        index = {(str(f), str(a), str(b)): i for i, (f, a, b) in enumerate(zip(net["image"], net["face"], net["bbox"]))}
    with open(data / "pose_fitted/results.csv", encoding="utf8") as fh:
        reader = csv.DictReader(fh)
        rows = list(reader)
    # Faces found in a turned picture (estimate_pose --turns) keep their turn.
    turn = ["turn"] if "turn" in (reader.fieldnames or []) else []
    out_dir = data / (profile.folder if profile else "pose_v2")
    out_dir.mkdir(exist_ok=True)
    stats, confs = Counter(), []
    with open(out_dir / "results.csv", "w", newline="", encoding="utf8") as fh:
        writer = csv.DictWriter(fh, fieldnames=ep.RESULT_FIELDS + turn + EXTRA, extrasaction="ignore", restval="")
        writer.writeheader()
        for r in rows:
            i = index.get((r["image"].replace("\\", "/"), r["face"], r["bbox"]))
            n = tuple(angles[i]) if i is not None else None
            wobble = float(gaps[i]) if i is not None else None
            raw = agreement[i] if agreement is not None and i is not None else None
            fused = pf.fuse(r, n, wobble, det_score=float(r["det_score"] or 0), agreement_net=raw)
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

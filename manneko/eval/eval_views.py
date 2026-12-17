"""Compare single and multiple views on identical evaluation faces.

    python -m manneko.eval.eval_views --data data --labels labels
    python -m manneko.eval.eval_views --hq --data data_hq --labels labels_hq
    python -m manneko.eval.eval_views --adaptive

Use --crops-data for a separate library containing indexed label crops and images.
The fused comparison reads both saved tables before browser visibility filters.
"""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from manneko import ROOT
from manneko.pipeline import hq
from manneko.pose import pose_net as pn, yaw_calibration as cal


def label_sensitivity(truth, before, after, degrees=5, trials=5000):
    """Stress test with an independent, fixed-size rotation per label and trial."""
    rng = np.random.default_rng(82)
    delta = []
    for start in range(0, trials, 100):
        shape = (min(trials - start, 100), len(truth), 3)
        axes = rng.normal(size=shape)
        axes /= np.linalg.norm(axes, axis=-1, keepdims=True)
        turns = Rotation.from_rotvec(axes.reshape(-1, 3) * degrees, degrees=True)
        targets = truth @ turns.as_matrix().reshape(*shape, 3)

        def error(estimate):
            trace = np.einsum("tnij,nij->tn", targets, estimate)
            return np.degrees(np.arccos(np.clip((trace - 1) / 2, -1, 1)))

        delta.append((error(before) - error(after)).mean(axis=1))
    return np.concatenate(delta)


def summarize(title, truth, before, after, *, human=False):
    """Paired rotation errors, with sensitivity to the most favorable examples."""
    target = Rotation.from_matrix(truth).inv()
    old, new = [np.degrees((target * Rotation.from_matrix(r)).magnitude()) for r in (before, after)]
    gain = old - new
    print(f"{title} (n={len(old)}): mean {old.mean():.3f} -> {new.mean():.3f}, "
          f"median {np.median(old):.3f} -> {np.median(new):.3f}, "
          f"within 10 deg {sum(old <= 10)} -> {sum(new <= 10)}")
    if len(old) > 3:
        print(f"  Mean gain excluding the three largest improvements: {np.sort(gain)[:-3].mean():.3f} deg")
    if human:
        noisy = label_sensitivity(truth, before, after)
        low, high = np.quantile(noisy, [.025, .975])
        print(f"  Mean gain with 5 deg random label shifts: {noisy.mean():.3f} deg "
              f"(middle 95% of trials {low:.3f} to {high:.3f})")


def read_table(path):
    angles = {}
    with path.open(encoding="utf8") as fh:
        for row in csv.DictReader(fh):
            key = Path(row["image"]).stem, int(row["face"])
            if key in angles:
                raise ValueError(f"Ambiguous face {key} in {path}")
            angles[key] = [float(row[k]) for k in pn.AXES] if row["yaw"] else None
    return angles


def network_pair(model, device, crops, strategy):
    original, _ = pn.predict(model, crops, device)
    extra, _ = pn.predict(model, crops, device, multiview=strategy)
    return original, extra


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--hq", action="store_true", help="compare the Pixiv and osu! previews")
    ap.add_argument("--adaptive", action="store_true", help="compare saved hq-multi and hq-adaptive fusion")
    ap.add_argument("--data", type=Path)
    ap.add_argument("--labels", type=Path)
    ap.add_argument("--crops-data", type=Path)
    ap.add_argument("--render-data", type=Path, help="library containing crops/grid_*.npz")
    ap.add_argument("--renders", action="store_true", help="also check grid renders with known poses")
    args = ap.parse_args()
    if args.adaptive:
        args.hq = True
        if args.renders:
            ap.error("--adaptive compares saved library poses only")
    args.data = args.data or ROOT / ("data_hq" if args.hq else "data")
    args.labels = args.labels or ROOT / ("labels_hq" if args.hq else "labels")
    data = args.crops_data or args.data
    rows = hq.read_labels(args.labels)
    split = hq.load_split(args.labels / "split.json")
    sets = hq._label_sets(rows, split, data)
    names = ("shared", "hq-multi") if args.hq else ("danbooru", "danbooru-multi")
    if args.adaptive:
        names = ("hq-multi", "hq-adaptive")
    profiles = [cal.PROFILES[k] for k in names]
    strategy = profiles[1].multiview
    if args.hq:
        sources = hq.source_index(args.data)
    tables = [read_table(args.data / p.folder / "results.csv") for p in profiles]
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model = None if args.adaptive else pn.load_model(profiles[0].checkpoint, device)
    results = []
    for which in ("heldout", "random"):
        crops, kept = hq.label_crops(rows, sets[which], data)
        if not kept:
            raise SystemExit(f"No {which} faces. Check the split, library images and indexed crops.")
        truth = pn.angles_to_matrix_np([[r["label"][k] for k in pn.AXES] for r in kept])
        network = () if args.adaptive else network_pair(model, device, crops, strategy)
        if network:
            summarize(f"{which} network", truth, *network)
        keys = [(Path(r["filename"]).stem, int(r["face"])) for r in kept]
        paired = [i for i, key in enumerate(keys) if all(t.get(key) is not None for t in tables)]
        if len(paired) != len(keys):
            print(f"{which}: {len(keys)-len(paired)} faces without both table entries")
        if paired:
            poses = [pn.angles_to_matrix_np([t[keys[i]] for i in paired]) for t in tables]
            summarize(f"{which} fused", truth[paired], *poses, human=True)
            if args.hq:
                origins = np.array([sources[keys[i][0]] for i in paired])
                results.append((origins, truth[paired], *poses, *(n[paired] for n in network)))
                for origin in np.unique(origins):
                    mask = origins == origin
                    summarize(f"{origin} {which} fused", truth[paired][mask], *(p[mask] for p in poses))

    if results:
        origins, truth, old, new, *network = map(np.concatenate, zip(*results))
        for origin in [*np.unique(origins), "all"]:
            mask = origins == origin if origin != "all" else slice(None)
            if network:
                summarize(f"{origin} network", truth[mask], *(n[mask] for n in network))
            summarize(f"{origin} fused", truth[mask], old[mask], new[mask], human=True)

    if args.renders:
        # Skip characters with corresponding synthetic training crops.
        paths = [p for p in sorted(((args.render_data or data) / "crops").glob("grid_*.npz"))
                 if not list(p.parent.glob(f"synth*_{p.stem[5:]}.npz")) and p.stem != "grid_Seed-san"]
        if not paths:
            raise SystemExit("No eligible grid renders found")
        images, angles = [], []
        for path in paths:
            with np.load(path) as grid:
                images.append(grid["crops"])
                angles.append(grid["angles"])
        crops = np.concatenate(images)
        truth = pn.angles_to_matrix_np(np.concatenate(angles))
        summarize("renders", truth, *network_pair(model, device, crops, strategy))
        turns = np.random.default_rng(32).integers(1, 4, len(crops))
        rotated = np.stack([np.rot90(c, k) for c, k in zip(crops, turns)])
        # np.rot90 turns counterclockwise, while positive camera roll is clockwise.
        transform = Rotation.from_euler("z", -90 * turns[:, None], degrees=True).as_matrix()
        summarize("rotated renders", transform @ truth, *network_pair(model, device, rotated, strategy))


if __name__ == "__main__":
    main()

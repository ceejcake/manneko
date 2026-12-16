"""Style-aware reference quality: learn the human ratings from what the drawing looks like.

The browser's "reference quality" (face detail) is a hand-made rank from crop size and edge
energy (scan_detail.py). Edge energy rewards busy rendering, so it can mark a clean line-art
face down even when it reads well for construction. This script learns from the ratings in
both review tools instead:

    labels/quality.jsonl   overall      Good / Acceptable / Poor  (keys 1-3; Keep / Skip = Good / Poor)
    labels/aspects.jsonl   construction Readable / Partly / Unreadable (keys 4-6)
                           proportions  Holds up / Cheated / Breaks    (keys 7-9)

Features come from the anime-pretrained ConvNeXt (models/wd-convnext-tagger-v3), which
already separates art styles well, plus the three detail measurements. Each target gets
a ridge regression whose strength is picked by exact leave-one-out error, so the reported
scores are out-of-sample, compared against the edge score on the same faces.

    .venv-gpu/Scripts/python.exe -m manneko.pipeline.quality_model embed            # once, ~33k crops, a few minutes on the GPU
    .venv-gpu/Scripts/python.exe -m manneko.pipeline.quality_model train            # cross-validated report per target
    .venv-gpu/Scripts/python.exe -m manneko.pipeline.quality_model train --write    # also data/quality_pred.csv for every face

Needs data/crops/real.npy from `pose_data.py real`. The predictions are not used by the
site yet; treat the report as the go/no-go. With fewer than ~200 ratings per target the
numbers are noisy.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from pathlib import Path

import numpy as np

from manneko import ROOT

CROPS = ROOT / "data/crops"
EMBED = ROOT / "data/quality_embed.npz"
PRED = ROOT / "data/quality_pred.csv"
LABELS = ROOT / "labels"
SCORE = {"good": 2, "acceptable": 1, "fair": 1, "poor": 0}
TARGETS = ("overall", "construction", "proportions")
MIN_RATINGS = 20


def configure(data: Path, labels: Path) -> None:
    """Point the model at a library (data/ + labels/ by default; data_hq/ + labels_hq/ for HQ)."""
    global CROPS, EMBED, PRED, LABELS, DATA
    DATA, LABELS = Path(data), Path(labels)
    CROPS, EMBED, PRED = DATA / "crops", DATA / "quality_embed.npz", DATA / "quality_pred.csv"


DATA = ROOT / "data"


def box_key(file: str, bbox) -> tuple:
    vals = bbox.split() if isinstance(bbox, str) else bbox
    return (file.replace("\\", "/"), *(round(float(v)) for v in vals))


# ---------------------------------------------------------------------------
# Embeddings
# ---------------------------------------------------------------------------

def do_embed(args) -> None:
    import timm
    import torch
    import torch.nn.functional as F
    from safetensors.torch import load_file
    from manneko.pose.pose_net import BACKBONE, normalise

    crops = np.load(CROPS / "real.npy", mmap_mode="r")
    index = np.load(CROPS / "real_index.npz")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = timm.create_model("convnext_base", pretrained=False, num_classes=0, act_layer="gelu_tanh")
    state = {k: v for k, v in load_file(str(BACKBONE)).items() if not k.startswith("head.fc")}
    model.load_state_dict(state, strict=False)
    model = model.eval().to(device).to(memory_format=torch.channels_last)
    half = device == "cuda"
    if half:
        model = model.half()

    n = len(crops)
    feats = np.zeros((n, 2 * model.num_features), np.float16)
    start = time.time()
    with torch.inference_mode():
        for s in range(0, n, args.batch):
            x = torch.from_numpy(np.ascontiguousarray(crops[s:s + args.batch])).to(device)
            x = x.permute(0, 3, 1, 2).float()
            # Two views: the whole head with some shoulders (style, hair, silhouette), and
            # the central face region enlarged (line quality, eyes, how the features sit).
            face = F.interpolate(x[:, :, 64:192, 64:192], size=256, mode="bilinear", align_corners=False)
            x = normalise(torch.cat([x, face])).contiguous(memory_format=torch.channels_last)
            out = model(x.half() if half else x).float()
            b = len(out) // 2
            feats[s:s + b] = torch.cat([out[:b], out[b:]], 1).cpu().numpy()
            if (s // args.batch) % 50 == 0:
                print(f"  {s + b:,}/{n:,}  {(s + b) / (time.time() - start):.0f} crops/s", flush=True)
    np.savez(EMBED, feats=feats, image=index["image"], face=index["face"], bbox=index["bbox"], ok=index["ok"])
    print(f"{n:,} embeddings ({feats.shape[1]}-d) -> {EMBED}")


# ---------------------------------------------------------------------------
# Ratings
# ---------------------------------------------------------------------------

def read_jsonl(path: Path):
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf8").splitlines():
        try:
            rows.append(json.loads(line))
        except ValueError:
            continue
    return rows


def load_ratings() -> dict[str, dict[tuple, int]]:
    """target -> {face box key: 0..2}, the latest record per face (and aspect) winning."""
    latest: dict[tuple, dict] = {}
    for row in read_jsonl(LABELS / "quality.jsonl"):
        row = dict(row, aspect="overall", score=row.get("rating"))
        slot = (row["key"], "overall")
        if slot not in latest or row["saved_ns"] > latest[slot]["saved_ns"]:
            latest[slot] = row
    for row in read_jsonl(LABELS / "aspects.jsonl"):
        slot = (row.get("key"), row.get("aspect"))
        if slot not in latest or row["saved_ns"] > latest[slot]["saved_ns"]:
            latest[slot] = row
    out = {t: {} for t in TARGETS}
    for (_, aspect), row in latest.items():
        if aspect in out and row["score"] in SCORE and row.get("bbox"):
            out[aspect][box_key(row["file"], row["bbox"])] = SCORE[row["score"]]
    # A Good overall rating means the face passes: an aspect never scored for it counts as
    # the best score (the review tools now save it that way; this covers older ratings).
    for (key, aspect), row in list(latest.items()):
        if aspect == "overall" and row["score"] == "good" and row.get("bbox"):
            for target in TARGETS[1:]:
                if (key, target) not in latest:
                    out[target][box_key(row["file"], row["bbox"])] = SCORE["good"]
    return out


def detail_metrics() -> dict[tuple, tuple]:
    path = DATA / "face_detail.csv"
    with path.open(encoding="utf8") as fh:
        return {box_key(r["file"], r["bbox"]): (float(r["pixels"]), float(r["share"]), float(r["detail"]),
                                                float(r["sharpness"]) if r.get("sharpness") else np.nan)
                for r in csv.DictReader(fh)}


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

def ridge_loo(X: np.ndarray, y: np.ndarray, lams) -> tuple[float, np.ndarray]:
    """Kernel ridge with a linear kernel. Returns the strength with the lowest exact
    leave-one-out error and its out-of-sample predictions."""
    K = X @ X.T
    best = None
    for lam in lams:
        H = K @ np.linalg.inv(K + lam * np.eye(len(K)))   # hat matrix (y is centred)
        pred = H @ y
        loo = y - (y - pred) / (1 - np.diag(H))
        err = float(np.mean((loo - y) ** 2))
        if best is None or err < best[0]:
            best = (err, lam, loo)
    return best[1], best[2]


def features(emb: np.ndarray, metrics: np.ndarray, mu=None, sd=None):
    e = emb.astype(np.float32)
    e /= np.linalg.norm(e, axis=1, keepdims=True) + 1e-6
    cols = [np.log1p(metrics[:, 0]), np.log1p(metrics[:, 1]), metrics[:, 2]]
    if metrics.shape[1] > 3:   # sharpness (scan_detail), when the detail scan has it
        cols.append(np.log1p(metrics[:, 3]))
    m = np.column_stack(cols)
    if mu is None:
        mu, sd = m.mean(0), m.std(0) + 1e-6
    # The detail measurements get a weight comparable to the whole embedding.
    return np.hstack([e, 0.5 * (m - mu) / sd]), mu, sd


def spearman(a, b) -> float:
    from scipy.stats import spearmanr
    return float(spearmanr(a, b).statistic)


def pair_accuracy(score, y) -> float:
    """Share of differently rated pairs that the score orders the same way as the human."""
    s, t = np.asarray(score)[:, None], np.asarray(y)[:, None]
    mask = (t - t.T) > 0
    return float(((s - s.T)[mask] > 0).mean() + 0.5 * ((s - s.T)[mask] == 0).mean()) if mask.any() else float("nan")


def load_library(data: Path, labels: Path) -> dict:
    """One library's embeddings, detail measurements and ratings, as do_train needs them."""
    configure(data, labels)
    emb = np.load(EMBED)
    keys = [box_key(f, b) for f, b in zip(emb["image"], emb["bbox"])]
    detail = detail_metrics()
    width = max((len(v) for v in detail.values()), default=3)
    metrics = np.array([detail.get(k, (np.nan,) * width) for k in keys], np.float32)
    if width > 3 and np.isnan(metrics[:, 3]).all():
        metrics = metrics[:, :3]   # an old detail scan without sharpness
    # A few crops overflow in half precision and come out as inf/NaN embeddings: leave them out
    # (no prediction) rather than let one NaN spread into the scores.
    finite = np.concatenate([np.isfinite(emb["feats"][s:s + 4096].astype(np.float32)).all(1)
                             for s in range(0, len(keys), 4096)] or [np.zeros(0, bool)])
    if (~finite).any():
        print(f"{data}: {int((~finite).sum())} faces left out, their embeddings overflowed")
    return {"data": Path(data), "pred": PRED, "emb": emb, "metrics": metrics,
            "row_of": {k: i for i, k in enumerate(keys) if emb["ok"][i]},
            "has": emb["ok"] & ~np.isnan(metrics).any(1) & finite, "ratings": load_ratings()}


def do_train(args) -> None:
    """Fit one model on the ratings of every library given (args.libs, default the configured
    one), report it, and with --write score every face of each library into its quality_pred.csv."""
    libs = [load_library(d, l) for d, l in (getattr(args, "libs", None) or [(DATA, LABELS)])]
    width = min(lib["metrics"].shape[1] for lib in libs)   # sharpness only if every library has it
    for lib in libs:
        lib["metrics"] = lib["metrics"][:, :width]
    lams = np.logspace(-3, 2, 11)
    models, rated = {}, {}

    print(f"{'target':13} {'n':>4}  {'model rho':>8} {'edge rho':>7}  {'model pairs':>11} {'edge pairs':>10}")
    for target in TARGETS:
        feats, mets, y, per_lib, missing = [], [], [], [], 0
        for lib in libs:
            pairs = [(lib["row_of"][k], v) for k, v in lib["ratings"][target].items()
                     if k in lib["row_of"] and lib["has"][lib["row_of"][k]]]
            missing += len(lib["ratings"][target]) - len(pairs)
            per_lib.append(len(pairs))
            if pairs:
                rows, ys = map(np.array, zip(*pairs))
                feats.append(lib["emb"]["feats"][rows])
                mets.append(lib["metrics"][rows])
                y.append(ys)
        n = sum(per_lib)
        where = " + ".join(f"{c} {lib['data'].name}" for c, lib in zip(per_lib, libs) if c) if len(libs) > 1 else ""
        if n < MIN_RATINGS:
            print(f"{target:13} {n:>4}  too few ratings (need {MIN_RATINGS}+)"
                  + (f", {missing} not in the crop cache" if missing else ""))
            continue
        y = np.concatenate(y)
        if len(set(y.tolist())) < 2:
            print(f"{target:13} {n:>4}  every rating is the same score; needs some lower ones to learn from")
            continue
        m = np.concatenate(mets)
        X, mu, sd = features(np.concatenate(feats), m)
        ym = y.mean()
        lam, loo = ridge_loo(X, y - ym, lams)
        edge = m[:, 2]
        print(f"{target:13} {n:>4}  {spearman(loo, y):>8.2f} {spearman(edge, y):>7.2f}"
              f"  {pair_accuracy(loo, y):>11.0%} {pair_accuracy(edge, y):>10.0%}   lambda={lam:g}"
              + (f"  ({where})" if where else "")
              + (f"  ({missing} rated faces not in the crop cache)" if missing else ""))
        models[target] = (X, y - ym, ym, lam, mu, sd)
        rated[target] = n
    if sum(len(lib["ratings"]["overall"]) for lib in libs) < 200:
        print("\nUnder ~200 ratings per target these scores move a lot between runs of rating. "
              "rho is Spearman rank correlation; pairs is how often the score orders two differently rated faces correctly.")

    if args.write and models:
        weights = {}
        for target, (X, yc, ym, lam, mu, sd) in models.items():
            alpha = np.linalg.solve(X @ X.T + lam * np.eye(len(X)), yc)
            weights[target] = (X.T @ alpha, ym, mu, sd)
        for lib in libs:
            data, idx = lib["emb"], np.flatnonzero(lib["has"])
            out = {}
            for target, (w, ym, mu, sd) in weights.items():
                preds = np.empty(len(idx), np.float32)
                for s in range(0, len(idx), 4096):
                    part, _, _ = features(data["feats"][idx[s:s + 4096]], lib["metrics"][idx[s:s + 4096]], mu, sd)
                    preds[s:s + 4096] = part @ w + ym
                out[target] = np.clip(preds / 2, 0, 1)
            # Written whole and then swapped in: a running app may read the file at any moment.
            tmp = lib["pred"].with_suffix(".csv.tmp")
            with tmp.open("w", newline="", encoding="utf8") as fh:
                wr = csv.writer(fh)
                wr.writerow(["file", "face", "bbox", *out])
                for j, i in enumerate(idx):
                    wr.writerow([data["image"][i], data["face"][i], data["bbox"][i], *(f"{out[t][j]:.3f}" for t in out)])
            for attempt in range(20):
                try:
                    os.replace(tmp, lib["pred"])
                    break
                except PermissionError:   # Windows: a reader still has it open
                    if attempt == 19:
                        raise
                    time.sleep(0.25)
            print(f"{len(idx):,} predictions (0 = poor, 1 = good) -> {lib['pred']}")
            # What made these scores, for the public build's version line (deploy/manneko/build.py).
            lib["pred"].with_suffix(".json").write_text(json.dumps(
                {"ratings": rated, "trained": time.strftime("%Y-%m-%d %H:%M")}), encoding="utf8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("embed", help="tagger embeddings for every cached library crop")
    e.add_argument("--batch", type=int, default=64)
    t = sub.add_parser("train", help="cross-validated ridge per rating target")
    t.add_argument("--write", action="store_true", help="also write data/quality_pred.csv")
    for p in (e, t):
        p.add_argument("--data", type=Path, default=ROOT / "data", help="library folder (default data)")
        p.add_argument("--labels", type=Path, default=ROOT / "labels", help="labels folder (default labels)")
    args = ap.parse_args()
    configure(args.data, args.labels)
    {"embed": do_embed, "train": do_train}[args.cmd](args)


if __name__ == "__main__":
    main()

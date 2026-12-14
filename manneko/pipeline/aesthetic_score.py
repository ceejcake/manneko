"""Local aesthetic scores for the library, from two off-the-shelf anime scorers.

Danbooru's own score mostly measures popularity (and grows with the site's age), so this
tries ready-made models that judge the drawing itself. Both run offline from models/:

    anime_aesthetic   deepghs/anime_aesthetic, swinv2pv3_v0_448_ls0.2_x (ONNX, DirectML GPU).
                      Trained on Danbooru, 7 grades worst..masterpiece; the score is the
                      expected grade 0..6, the percentile is against deepghs' own sample.
    waifu_scorer      Eugeoter/waifu-scorer-v3: an MLP on CLIP ViT-L/14 image embeddings
                      (timm vit_large_patch14_clip_224.openai, CUDA). Score ~0..10.

Each face gets both scores twice: on the whole image (what the models were trained on) and
on a head crop framed like the pose crops (pose_data.py: square, 2.3x the face box).

    .venv-gpu/Scripts/python.exe -m manneko.pipeline.aesthetic_score score            # ~33k faces / ~28k images
    .venv-gpu/Scripts/python.exe -m manneko.pipeline.aesthetic_score score --limit 200
    .venv-gpu/Scripts/python.exe -m manneko.pipeline.aesthetic_score compare          # vs labels/quality.jsonl
    .venv-gpu/Scripts/python.exe -m manneko.pipeline.aesthetic_score compare --sheet  # + best/worst contact sheets

`score` appends to data/aesthetic.csv and skips images already in it, so it can be stopped
and resumed. Nothing in the site or the download pipeline reads these scores yet.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

# Everything is already on disk (the CLIP weights in the Hugging Face cache), so don't touch
# the network. Set HF_HUB_OFFLINE=0 on a machine that still has to fetch CLIP once.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from manneko import ROOT

IMAGES = ROOT / "data/images"
INDEX = ROOT / "data/crops/real_index.npz"
OUT = ROOT / "data/aesthetic.csv"
DBA_DIR = ROOT / "models/anime_aesthetic/swinv2pv3_v0_448_ls0.2_x"
WAIFU = ROOT / "models/waifu_scorer_v3/model.safetensors"
CLIP_NAME = "vit_large_patch14_clip_224.openai"
DBA_LABELS = ["worst", "low", "normal", "good", "great", "best", "masterpiece"]  # score = index
SPAN = 2.3          # head crop side / longer face-box side, same as pose_data.py
COLUMNS = ["file", "face", "bbox", "img_dba", "img_dba_pct", "img_waifu", "crop_dba", "crop_dba_pct", "crop_waifu"]

Image.MAX_IMAGE_PIXELS = None


# ---------------------------------------------------------------------------
# Images
# ---------------------------------------------------------------------------

def load_rgb(path: Path) -> tuple[Image.Image, float]:
    """RGB with transparency flattened onto white, as imgutils does, and the factor from
    original-file pixels (what the face boxes use) to the decoded image."""
    im = Image.open(path)
    width = im.width
    im.draft("RGB", (1600, 1600))   # JPEG: decode at reduced size when the file is huge
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        im = Image.alpha_composite(bg, im)
    im = im.convert("RGB")
    return im, im.width / width


def head_crop(im: Image.Image, bbox: str, scale: float) -> Image.Image:
    x0, y0, x1, y1 = (float(v) * scale for v in bbox.split())
    side = max(x1 - x0, y1 - y0) * SPAN
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    box = [round(cx - side / 2), round(cy - side / 2), round(cx + side / 2), round(cy + side / 2)]
    canvas = Image.new("RGB", (box[2] - box[0], box[3] - box[1]), (255, 255, 255))
    inner = (max(box[0], 0), max(box[1], 0), min(box[2], im.width), min(box[3], im.height))
    if inner[2] > inner[0] and inner[3] > inner[1]:
        canvas.paste(im.crop(inner), (inner[0] - box[0], inner[1] - box[1]))
    return canvas


def dba_input(im: Image.Image) -> np.ndarray:
    """imgutils ClassifyModel preprocessing: stretch to 448, [-1, 1], CHW."""
    a = np.asarray(im.resize((448, 448), Image.BILINEAR), np.float32) / 255.0
    return ((a - 0.5) / 0.5).transpose(2, 0, 1)


def clip_input(im: Image.Image) -> np.ndarray:
    """CLIP preprocessing: shorter side to 224 (bicubic), centre crop, CLIP mean/std."""
    w, h = im.size
    s = 224 / min(w, h)
    im = im.resize((max(224, round(w * s)), max(224, round(h * s))), Image.BICUBIC)
    left, top = (im.width - 224) // 2, (im.height - 224) // 2
    a = np.asarray(im.crop((left, top, left + 224, top + 224)), np.float32) / 255.0
    mean = np.array([0.48145466, 0.4578275, 0.40821073], np.float32)
    std = np.array([0.26862954, 0.26130258, 0.27577711], np.float32)
    return ((a - mean) / std).transpose(2, 0, 1)


def prepare(job):
    """One image -> model inputs for the whole image and each of its faces."""
    file, faces = job
    try:
        im, scale = load_rgb(IMAGES / file)
    except Exception as e:   # noqa: BLE001 - a broken file should not stop a 30k run
        return file, faces, None, str(e)
    views = [im] + [head_crop(im, bbox, scale) for _, bbox in faces]
    return file, faces, (np.stack([dba_input(v) for v in views]), np.stack([clip_input(v) for v in views])), None


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

class Scorers:
    def __init__(self):
        import onnxruntime as ort
        import timm
        import torch
        from safetensors.torch import load_file

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        providers = [p for p in ("DmlExecutionProvider", "CPUExecutionProvider") if p in ort.get_available_providers()]
        self.dba = ort.InferenceSession(str(DBA_DIR / "model.onnx"), providers=providers)
        print(f"anime_aesthetic on {self.dba.get_providers()[0]}")
        samples = np.load(DBA_DIR / "samples.npz")["arr_0"]
        self.pct_x, self.pct_y = samples[0], samples[1]

        self.clip = timm.create_model(CLIP_NAME, pretrained=True).eval().to(self.device)
        nn = torch.nn
        self.mlp = nn.Sequential(
            nn.Linear(768, 2048), nn.ReLU(), nn.BatchNorm1d(2048), nn.Dropout(0.3),
            nn.Linear(2048, 512), nn.ReLU(), nn.BatchNorm1d(512), nn.Dropout(0.3),
            nn.Linear(512, 256), nn.ReLU(), nn.BatchNorm1d(256), nn.Dropout(0.2),
            nn.Linear(256, 128), nn.ReLU(), nn.BatchNorm1d(128), nn.Dropout(0.1),
            nn.Linear(128, 32), nn.ReLU(), nn.Linear(32, 1),
        )
        self.mlp.load_state_dict({k.removeprefix("layers."): v for k, v in load_file(str(WAIFU)).items()})
        self.mlp = self.mlp.eval().to(self.device)
        if self.device == "cuda":
            self.clip = self.clip.half()
        print(f"waifu_scorer on {self.device}")

    def dba_scores(self, x: np.ndarray) -> np.ndarray:
        out = self.dba.run(["output"], {"input": x})[0].astype(np.float64)
        if not np.allclose(out.sum(1), 1, atol=1e-2):   # logits, not probabilities
            out = np.exp(out - out.max(1, keepdims=True))
            out /= out.sum(1, keepdims=True)
        return out @ np.arange(len(DBA_LABELS))

    def percentile(self, s: np.ndarray) -> np.ndarray:
        return np.interp(s, self.pct_x, self.pct_y)

    def waifu_scores(self, x: np.ndarray) -> np.ndarray:
        torch = self.torch
        with torch.inference_mode():
            t = torch.from_numpy(x).to(self.device)
            emb = self.clip(t.half() if self.device == "cuda" else t).float()
            emb = emb / emb.norm(dim=1, keepdim=True)
            return self.mlp(emb).squeeze(1).cpu().numpy()


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------

def do_score(args) -> None:
    index = np.load(INDEX)
    jobs: dict[str, list] = {}
    for file, face, bbox, ok in zip(index["image"], index["face"], index["bbox"], index["ok"]):
        if ok:
            jobs.setdefault(str(file), []).append((str(face), str(bbox)))
    done = set()
    if OUT.exists():
        with OUT.open(encoding="utf8") as fh:
            done = {r["file"] for r in csv.DictReader(fh)}
    todo = [(f, faces) for f, faces in jobs.items() if f not in done]
    if args.limit:
        todo = todo[:args.limit]
    print(f"{len(jobs):,} images in the library, {len(done):,} already scored, {len(todo):,} to do")
    if not todo:
        return

    sc = Scorers()
    new_file = not OUT.exists()
    fh = OUT.open("a", newline="", encoding="utf8")
    w = csv.writer(fh)
    if new_file:
        w.writerow(COLUMNS)
    start, n_faces, errors = time.time(), 0, 0
    pending: list = []   # (file, faces, views)

    def flush():
        nonlocal n_faces
        if not pending:
            return
        dba_x = np.concatenate([p[2][0] for p in pending])
        clip_x = np.concatenate([p[2][1] for p in pending])
        dba = np.concatenate([sc.dba_scores(dba_x[i:i + args.batch]) for i in range(0, len(dba_x), args.batch)])
        waifu = np.concatenate([sc.waifu_scores(clip_x[i:i + args.batch]) for i in range(0, len(clip_x), args.batch)])
        pct = sc.percentile(dba)
        at = 0
        for file, faces, _ in pending:
            img = at
            for j, (face, bbox) in enumerate(faces, start=1):
                c = at + j
                w.writerow([file, face, bbox, f"{dba[img]:.4f}", f"{pct[img]:.4f}", f"{waifu[img]:.4f}",
                            f"{dba[c]:.4f}", f"{pct[c]:.4f}", f"{waifu[c]:.4f}"])
            n_faces += len(faces)
            at += 1 + len(faces)
        pending.clear()
        fh.flush()

    def prepared():
        # Submit in chunks so decoded images don't pile up faster than the GPU eats them.
        with ThreadPoolExecutor(args.workers) as pool:
            for s in range(0, len(todo), 128):
                yield from pool.map(prepare, todo[s:s + 128])

    for i, (file, faces, views, err) in enumerate(prepared(), start=1):
        if err:
            errors += 1
            print(f"  skip {file}: {err}")
            continue
        pending.append((file, faces, views))
        if sum(len(p[2][0]) for p in pending) >= args.batch * 4:
            flush()
        if i % 500 == 0:
            rate = i / (time.time() - start)
            print(f"  {i:,}/{len(todo):,} images  {rate:.1f}/s  ~{(len(todo) - i) / rate / 60:.0f} min left",
                  flush=True)
    flush()
    fh.close()
    print(f"{n_faces:,} faces from {len(todo) - errors:,} images in {(time.time() - start) / 60:.1f} min"
          + (f", {errors} unreadable" if errors else "") + f" -> {OUT}")


def do_compare(args) -> None:
    import pyarrow.parquet as pq
    from manneko.pipeline.quality_model import box_key, detail_metrics, load_ratings, pair_accuracy, spearman

    with OUT.open(encoding="utf8") as fh:
        rows = {box_key(r["file"], r["bbox"]): r for r in csv.DictReader(fh)}
    detail = detail_metrics()
    cand = pq.read_table(ROOT / "data/candidates.parquet", columns=["id", "score", "favs"]).to_pydict()
    db = {f"{i}": (s, f) for i, s, f in zip(cand["id"], cand["score"], cand["favs"])}
    ratings = load_ratings()

    signals = {
        "anime_aesthetic, whole image": lambda r, k: float(r["img_dba"]),
        "anime_aesthetic, head crop": lambda r, k: float(r["crop_dba"]),
        "waifu_scorer, whole image": lambda r, k: float(r["img_waifu"]),
        "waifu_scorer, head crop": lambda r, k: float(r["crop_waifu"]),
        "edge score (current)": lambda r, k: detail.get(k, (np.nan,) * 3)[2],
        "danbooru score": lambda r, k: db.get(r["file"].split(".")[0], (np.nan, np.nan))[0],
        "danbooru favourites": lambda r, k: db.get(r["file"].split(".")[0], (np.nan, np.nan))[1],
    }
    print(f"{len(rows):,} faces scored\n")
    for target, rated in ratings.items():
        keys = [k for k in rated if k in rows]
        y = np.array([rated[k] for k in keys])
        if len(keys) < 20 or len(set(y.tolist())) < 2:
            print(f"{target}: {len(keys)} rated faces scored, "
                  + ("all the same rating" if len(keys) >= 20 else "too few") + "; skipped\n")
            continue
        counts = {s: int((y == v).sum()) for s, v in (("good", 2), ("acceptable", 1), ("poor", 0))}
        print(f"{target}: {len(keys)} rated faces ({', '.join(f'{v} {k}' for k, v in counts.items())})")
        print(f"  {'signal':32} {'rho':>6} {'pairs':>6}   mean by rating (good / acceptable / poor)")
        for name, fn in signals.items():
            s = np.array([fn(rows[k], k) for k in keys], np.float64)
            ok = ~np.isnan(s)
            means = " / ".join(f"{s[ok & (y == v)].mean():.2f}" if (ok & (y == v)).any() else "-" for v in (2, 1, 0))
            print(f"  {name:32} {spearman(s[ok], y[ok]):>6.2f} {pair_accuracy(s[ok], y[ok]):>6.0%}   {means}"
                  + (f"   (n={ok.sum()})" if ok.sum() < len(keys) else ""))
        print()
    print("rho: Spearman rank correlation with the rating. pairs: how often the signal orders two "
          "differently rated faces the same way you did (50% = chance).")

    if args.sheet:
        for col in ("img_dba", "crop_dba", "img_waifu", "crop_waifu"):
            contact_sheet(list(rows.values()), col)


def contact_sheet(rows: list[dict], col: str, n: int = 24, cell: int = 192) -> None:
    """Top and bottom n faces by one score, head crops, for eyeballing."""
    rows = sorted(rows, key=lambda r: float(r[col]))
    picks = {"lowest": rows[:n], "highest": rows[::-1][:n]}
    cols = 8
    sheet = Image.new("RGB", (cols * cell, 2 * ((n + cols - 1) // cols) * cell + 40), (30, 30, 30))
    y = 0
    for name, group in picks.items():
        for i, r in enumerate(group):
            im, scale = load_rgb(IMAGES / r["file"])
            tile = head_crop(im, r["bbox"], scale).resize((cell, cell), Image.LANCZOS)
            sheet.paste(tile, ((i % cols) * cell, y + (i // cols) * cell))
        y += ((n + cols - 1) // cols) * cell + 40
    path = ROOT / f"data/aesthetic_sheet_{col}.jpg"
    sheet.save(path, quality=88)
    print(f"{col}: lowest {n} on top, highest {n} below -> {path}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score", help="score every library face (resumable)")
    s.add_argument("--limit", type=int, default=0, help="only this many new images (for a test run)")
    s.add_argument("--batch", type=int, default=16)
    s.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 4))
    c = sub.add_parser("compare", help="agreement with the human quality ratings")
    c.add_argument("--sheet", action="store_true", help="also write best/worst contact sheets")
    args = ap.parse_args()
    {"score": do_score, "compare": do_compare}[args.cmd](args)


if __name__ == "__main__":
    main()

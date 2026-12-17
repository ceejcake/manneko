"""Make a smaller, self-contained copy of the project to work on another computer.

  export      Copy the code, the CSVs and the labels, shrink every image (1024 px long side by
              default) and rescale the face boxes in the CSVs to match, bundle the face detector's
              weights, and write setup / start files. Debug overlays, thumbnails, renders and logs
              are left out (the app rebuilds thumbnails on its own).
  merge-back  Run at home: bring labels and skips made in the copy back into this project.
              Quality and aspect ratings get their face boxes scaled back to the full-size
              images (and matched to this project's own boxes). Works on a git clone of the
              copy too: the copy's images aren't needed, only its labels and data/export_info.json
              (export_info.json at the top of copies made before the 2026-12-13 reorganisation).

    python -m manneko.export_portable export C:/Users/me/face-angle-portable [--zip]
    python -m manneko.export_portable merge-back C:/Users/me/face-angle-portable

Requires: pip install opencv-python-headless numpy pillow
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import time
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from manneko import ROOT

DATA = ROOT / "data"
LABELS = ROOT / "labels"
HF_HUB = Path.home() / ".cache" / "huggingface" / "hub"
DETECTOR_REPOS = ["models--hysts--anime-face-detector-yolov3", "models--hysts--anime-face-detector-hrnetv2"]

# Code folders copied whole (manneko/ holds the app and the pose estimators it needs live).
CODE_DIRS = ["manneko", "blender", "tests"]
INFO = Path("data") / "export_info.json"   # where an export records itself (see info_path)
DATA_FILES = ["selection.csv", "candidates.parquet", "popularity.json", "template_fitted.json"]
# Pose results folders: results.csv (bbox column) + processed.txt, image names rewritten to .jpg.
POSE_DIRS = ["pose", "pose_fitted", "pose_v2"]
POSE_NET = Path("models") / "pose_net" / "pose_net.pt"   # trained pose network, copied when present

# Same versions as the home computer, except torch: the plain PyPI build (CPU on Windows).
REQUIREMENTS = """\
# Python 3.13. Install with:  python -m pip install -r requirements.txt
torch==2.13.0
torchvision==0.28.0
anime-face-detector==0.1.0
huggingface_hub==2.6.0
numpy==2.4.4
opencv-python-headless==5.0.0.93
scipy==1.18.0
pillow==13.0.0
# Pose network for live estimates (app.py runs without it, solver only):
timm==1.0.32
# Only for danbooru_pipeline.py (downloading more images):
pyarrow==25.0.1
cheesechaser==0.2.2
"""

# Written into launchers/, so they step up to the copy's top folder first.
BAT_HEADER = r"""@echo off
cd /d "%~dp0.."
rem Use the bundled face detector weights; never try to download them.
set "HF_HUB_CACHE=%CD%\hf_cache\hub"
set "HF_HUB_OFFLINE=1"
setlocal
set "PY=.venv\Scripts\python.exe"
"""

APP_HEADER = BAT_HEADER + r"""if not exist "%PY%" (
    echo Run "1 - setup (run once).bat" first.
    pause
    exit /b 1
)
"""

START_FILES = {
    "1 - setup (run once).bat": BAT_HEADER + r"""if exist "%PY%" (
    "%PY%" -V && goto install
)
py -3.13 -m venv .venv && goto install
py -3.12 -m venv .venv && goto install
python -c "import sys; sys.exit(sys.version_info[:2] not in [(3,12),(3,13)])" && python -m venv .venv && goto install
echo Install Python 3.13 or 3.12 and try again.
pause
exit /b 1
:install
"%PY%" -m pip install -r requirements.txt
if errorlevel 1 (
    echo Installation failed. Check the error above and rerun setup.
    pause
    exit /b 1
)
echo.
echo Done. Start the app with "2 - label faces.bat" or "3 - browse references.bat".
pause
""",
    "2 - label faces.bat": APP_HEADER + r"""echo Loading the face detector (first start can take a minute) ...
"%PY%" -m manneko.app
pause
""",
    "6 - adaptive face height.bat": APP_HEADER + r"""echo Estimating compact facial proportions ...
"%PY%" -m manneko.app --adaptive
pause
""",
    "5 - test robust poses.bat": APP_HEADER + r"""echo Testing robust pose refinement on port 8001 ...
"%PY%" -m manneko.app --robust --port 8001
pause
""",
    "4 - test weighted poses.bat": APP_HEADER + r"""echo Testing landmark confidence weighting ...
"%PY%" -m manneko.app --weighted
pause
""",
    "3 - browse references.bat": APP_HEADER + r""""%PY%" -m manneko.app --no-detector
pause
""",
}

README = """\
Head angle references: portable copy
====================================

Exported {date} from {source}
Images: {n_images:,} (long side at most {max_side} px). Labels at export: {n_labels}.

Setup (once)
  1. Install Python 3.13 or 3.12 from python.org (tick "Add python.exe to PATH").
  2. Double-click launchers\\"1 - setup (run once).bat". It installs dependencies in .venv.
     Run setup again after moving the folder to a different PC.

Use
  launchers\\"2 - label faces.bat"         pose checker (needs the face detector); its Label queue opens the review page.
                                          Without a GPU each image takes a second or two.
  launchers\\"3 - browse references.bat"   reference browser only; starts instantly.
  The page opens at http://127.0.0.1:8000/

Bring your labels home
  Copy this whole folder back (or just its labels folder plus data\\export_info.json),
  then on the home computer run, from the project folder:
      python -m manneko.export_portable merge-back "<path to this folder>"
  Quality and aspect ratings made here store face boxes in the smaller images' pixels;
  merge-back scales them back to the full-size images. Angles are unaffected.

What's not included
  Debug overlays, thumbnails (rebuilt automatically), Blender renders, logs,
  data/template_fit (landmark cache in full-size pixels; manneko/pose/fit_template.py rebuilds it).
"""


# ---------------------------------------------------------------------------
# Images
# ---------------------------------------------------------------------------

def image_size(path: Path) -> tuple[int, int]:
    with Image.open(path) as im:
        return im.size


def export_image(src: Path, dst: Path, max_side: int, quality: int) -> tuple[float, float]:
    """Write src as a JPEG with the long side at most max_side. Returns the (x, y) scale."""
    if dst.exists():  # resumed run
        (w0, h0), (w1, h1) = image_size(src), image_size(dst)
        return w1 / w0, h1 / h0

    if src.suffix.lower() in {".jpg", ".jpeg"}:
        w0, h0 = image_size(src)
        if max(w0, h0) <= max_side:
            shutil.copyfile(src, dst)
            return 1.0, 1.0

    img = cv2.imdecode(np.fromfile(str(src), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError("could not decode")
    if img.dtype != np.uint8:
        img = (img / 257).astype(np.uint8)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:  # transparent PNG: flatten onto white, like danbooru_pipeline.shrink_images
        alpha = img[:, :, 3:4].astype(np.float32) / 255
        img = (img[:, :, :3] * alpha + 255 * (1 - alpha)).astype(np.uint8)
    h0, w0 = img.shape[:2]
    scale = min(1.0, max_side / max(h0, w0))
    if scale < 1:
        img = cv2.resize(img, (round(w0 * scale), round(h0 * scale)), interpolation=cv2.INTER_AREA)
    h1, w1 = img.shape[:2]
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("could not encode")
    tmp = dst.with_name(dst.stem + ".tmp.jpg")
    buf.tofile(str(tmp))
    tmp.replace(dst)
    return w1 / w0, h1 / h0


def export_images(out: Path, max_side: int, quality: int, limit: int, workers: int) -> dict[str, tuple]:
    """Returns {original file name: (new file name, sx, sy)} for every exported image."""
    src_dir, dst_dir = DATA / "images", out / "data" / "images"
    dst_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in src_dir.iterdir() if p.stem.isdigit()
                   and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})
    if limit:
        files = files[:limit]

    done: dict[str, tuple] = {}
    failed = []
    start = time.time()

    def work(p: Path):
        new_name = p.stem + ".jpg"
        try:
            return p.name, (new_name, *export_image(p, dst_dir / new_name, max_side, quality))
        except Exception as e:  # keep going; the image and its rows are left out
            return p.name, e

    with ThreadPoolExecutor(workers) as ex:
        for n, (name, result) in enumerate(ex.map(work, files), 1):
            if isinstance(result, Exception):
                failed.append(f"{name}: {result}")
            else:
                done[name] = result
            if n % 1000 == 0 or n == len(files):
                rate = n / max(time.time() - start, 1e-6)
                print(f"  images {n:,}/{len(files):,}  ({rate:.0f}/s, ETA {(len(files) - n) / rate / 60:.1f} min)",
                      flush=True)
    for line in failed:
        print(f"  skipped {line}")
    return done


# ---------------------------------------------------------------------------
# CSVs
# ---------------------------------------------------------------------------

def scale_bbox(bbox: str, sx: float, sy: float) -> str:
    v = [float(x) for x in bbox.split()]
    if len(v) != 4:
        return bbox
    return " ".join(str(round(c * s)) for c, s in zip(v, (sx, sy, sx, sy)))


def rewrite_csv(src: Path, dst: Path, file_col: str, images: dict[str, tuple], clear: tuple = ()) -> int:
    """Copy a per-face CSV, keeping rows whose image was exported, with names and boxes updated."""
    with open(src, encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        fields = reader.fieldnames or []
        rows = []
        for r in reader:
            name = Path(r[file_col].replace("\\", "/")).name
            if name not in images:
                continue
            new_name, sx, sy = images[name]
            r[file_col] = new_name
            if r.get("bbox"):
                r["bbox"] = scale_bbox(r["bbox"], sx, sy)
            for col in clear:
                r[col] = ""
            rows.append(r)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with open(dst, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    return len(rows)


def rewrite_processed(src: Path, dst: Path, images: dict[str, tuple]) -> None:
    keys = [line.strip() for line in src.read_text(encoding="utf-8").splitlines() if line.strip()]
    kept = [images[Path(k).name][0] for k in keys if Path(k).name in images]
    dst.write_text("\n".join(dict.fromkeys(kept)) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# export
# ---------------------------------------------------------------------------

def count_lines(path: Path) -> int:
    return sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip()) if path.exists() else 0


def cmd_export(args) -> None:
    out = Path(args.out).resolve()
    if out == ROOT or ROOT in out.parents:
        sys.exit("Pick an output folder outside the project (and ideally outside OneDrive).")
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    print(f"Shrinking images to {args.max_side}px -> {out / 'data' / 'images'}", flush=True)
    images = export_images(out, args.max_side, args.quality, args.limit, args.workers)

    print("Rewriting CSVs ...", flush=True)
    if (DATA / "final.csv").exists():
        n = rewrite_csv(DATA / "final.csv", out / "data" / "final.csv", "file", images)
        print(f"  final.csv: {n:,} references")
    for d in POSE_DIRS:
        if (DATA / d / "results.csv").exists():
            n = rewrite_csv(DATA / d / "results.csv", out / "data" / d / "results.csv", "image", images,
                            clear=("overlay",))
            print(f"  {d}/results.csv: {n:,} faces")
        if (DATA / d / "processed.txt").exists():
            rewrite_processed(DATA / d / "processed.txt", out / "data" / d / "processed.txt", images)
    for name in DATA_FILES:
        if (DATA / name).exists():
            shutil.copy2(DATA / name, out / "data" / name)

    from manneko.pipeline.scan_detail import main as measure_detail
    measure_detail(out / "data")
    print("Copying code, web pages and labels ...", flush=True)
    for name in CODE_DIRS:
        if (ROOT / name).exists():
            shutil.copytree(ROOT / name, out / name, dirs_exist_ok=True,
                            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    shutil.copytree(ROOT / "web", out / "web", dirs_exist_ok=True)
    if (ROOT / POSE_NET).exists():
        (out / POSE_NET).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / POSE_NET, out / POSE_NET)
    if LABELS.exists():
        shutil.copytree(LABELS, out / "labels", dirs_exist_ok=True)

    print("Bundling the face detector weights ...", flush=True)
    for repo in DETECTOR_REPOS:
        source = ROOT / "hf_cache" / "hub" / repo
        if not source.exists():
            source = HF_HUB / repo
        if source.exists():
            # Resolve the cache's links so the copy works anywhere.
            shutil.copytree(source, out / "hf_cache" / "hub" / repo, symlinks=False, dirs_exist_ok=True)
        else:
            print(f"  not in the Hugging Face cache: {repo} (offline labeling will be unavailable)")

    n_labels = count_lines(LABELS / "labels.jsonl")
    (out / "requirements.txt").write_text(REQUIREMENTS, encoding="utf-8")
    (out / "launchers").mkdir(exist_ok=True)
    for name, text in START_FILES.items():
        (out / "launchers" / name).write_text(text, encoding="utf-8", newline="\r\n")
    (out / "README.txt").write_text(README.format(
        date=datetime.now().strftime("%Y-%m-%d"), source=ROOT, n_images=len(images), max_side=args.max_side,
        n_labels=n_labels), encoding="utf-8")
    (out / INFO).write_text(json.dumps({
        "exported": datetime.now().isoformat(timespec="seconds"), "source": str(ROOT),
        "max_side": args.max_side, "images": len(images),
        "labels_at_export": n_labels, "skips_at_export": count_lines(LABELS / "skipped.jsonl"),
    }, indent=2), encoding="utf-8")

    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    print(f"\nDone in {(time.time() - t0) / 60:.1f} min: {out} ({size / 1e9:.2f} GB)")

    if args.zip:
        zip_path = make_zip(out)
        print(f"Zipped: {zip_path} ({zip_path.stat().st_size / 1e9:.2f} GB)")


def make_zip(folder: Path) -> Path:
    """Zip the folder; JPEGs are stored as-is (they don't compress), the rest is deflated."""
    zip_path = folder.with_suffix(".zip")
    tmp = zip_path.with_name(zip_path.name + ".partial")
    files = sorted(p for p in folder.rglob("*") if p.is_file())
    print(f"Zipping {len(files):,} files -> {zip_path} ...", flush=True)
    with zipfile.ZipFile(tmp, "w", allowZip64=True) as zf:
        for i, p in enumerate(files, 1):
            method = zipfile.ZIP_STORED if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".zip"} \
                else zipfile.ZIP_DEFLATED
            zf.write(p, Path(folder.name) / p.relative_to(folder), compress_type=method)
            if i % 5000 == 0:
                print(f"  {i:,}/{len(files):,}", flush=True)
    tmp.replace(zip_path)
    return zip_path


# ---------------------------------------------------------------------------
# merge-back
# ---------------------------------------------------------------------------

def norm(line: str) -> str | None:
    """A record in a canonical form, for spotting duplicates."""
    try:
        return json.dumps(json.loads(line), sort_keys=True, ensure_ascii=False)
    except ValueError:
        return None


def merge_jsonl(src: Path, dst: Path) -> int:
    """Append records from src that dst doesn't have yet. Returns how many were added."""
    if not src.exists():
        return 0
    existing = dst.read_text(encoding="utf-8") if dst.exists() else ""
    have = {norm(line) for line in existing.splitlines()}
    new = []
    for line in src.read_text(encoding="utf-8").splitlines():
        key = norm(line)
        if key and key not in have:
            have.add(key)
            new.append(line.strip())
    if new:
        dst.parent.mkdir(parents=True, exist_ok=True)
        with open(dst, "a", encoding="utf-8") as fh:
            if existing and not existing.endswith("\n"):
                fh.write("\n")
            fh.write("\n".join(new) + "\n")
    return len(new)


# Ratings of library faces (Good/Acceptable/Poor, construction, perspective) store the face
# box in the copy's shrunken image pixels; quality_model.py and the review tools find the face
# again by that box, so it has to be scaled back up. Pose labels (labels.jsonl) carry their own
# image in labels/images and are consistent as they are; skips and reviews use scale-free keys.
BOXED_RATINGS = ["quality.jsonl", "aspects.jsonl"]
SNAP_IOU = 0.7   # a scaled box this close to one of this project's face boxes becomes that box


def box_iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


class HomePixels:
    """Maps face boxes from a portable copy's images to this project's (full-size) images."""

    def __init__(self, src: Path, max_side: int):
        self.src, self.max_side = src, max_side
        img_dir = DATA / "images"
        self.images = {p.stem: p for p in img_dir.iterdir() if p.is_file()} if img_dir.exists() else {}
        # Every face box this project knows per image. The tables don't always agree on a face's
        # box (or its index), so the closest one wins rather than the first one found.
        self.boxes: dict[str, set[tuple[float, ...]]] = {}
        tables = [(DATA / "final.csv", "file")] + [(DATA / d / "results.csv", "image") for d in POSE_DIRS]
        for path, col in tables:
            if not path.exists():
                continue
            with open(path, encoding="utf-8", newline="") as fh:
                for r in csv.DictReader(fh):
                    v = (r.get("bbox") or "").split()
                    if len(v) == 4 and r.get(col):
                        stem = Path(r[col].replace("\\", "/")).stem
                        self.boxes.setdefault(stem, set()).add(tuple(float(x) for x in v))
        self._scales: dict[str, tuple[float, float]] = {}

    def scale(self, stem: str) -> tuple[float, float]:
        """(x, y) factor from this project's image to the copy's, as export_image made it."""
        if stem not in self._scales:
            w0, h0 = image_size(self.images[stem])
            copy = self.src / "data" / "images" / f"{stem}.jpg"
            if copy.exists():   # the copy's own image is the exact answer
                w1, h1 = image_size(copy)
                self._scales[stem] = (w1 / w0, h1 / h0)
            else:               # e.g. a git clone without images: redo export_image's arithmetic
                s = min(1.0, self.max_side / max(w0, h0))
                self._scales[stem] = (1.0, 1.0) if s >= 1 else (round(w0 * s) / w0, round(h0 * s) / h0)
        return self._scales[stem]

    def upscale(self, rec: dict) -> tuple[dict, str]:
        """The record in this project's pixels, and how: snapped / scaled / same / no image."""
        stem = Path(str(rec.get("file", ""))).stem
        bbox = rec.get("bbox")
        if stem not in self.images or not bbox or len(bbox) != 4:
            return rec, "no image"
        sx, sy = self.scale(stem)
        box = [float(c) / s for c, s in zip(bbox, (sx, sy, sx, sy))]
        ref = max(self.boxes.get(stem, ()), key=lambda b: box_iou(box, b), default=None)
        if ref is not None and box_iou(box, ref) >= SNAP_IOU:
            new_box, how = [float(c) for c in ref], "snapped"
        elif (sx, sy) == (1.0, 1.0):
            new_box, how = [float(c) for c in bbox], "same"
        else:
            new_box, how = [round(c, 1) for c in box], "scaled"
        new_file = self.images[stem].name
        if new_box == [float(c) for c in bbox] and new_file == rec.get("file"):
            return rec, how
        # metrics (pixels, share, detail) stay as measured in the copy; nothing at home reads them.
        return dict(rec, file=new_file, bbox=new_box,
                    portable={"file": rec.get("file"), "bbox": bbox}), how


def info_path(src: Path) -> Path:
    """A copy's export_info.json: data/ since the 2026-12-13 reorganisation, the top folder before."""
    return src / INFO if (src / INFO).exists() else src / "export_info.json"


def export_time_ns(src: Path) -> int | None:
    try:
        info = json.loads(info_path(src).read_text(encoding="utf-8"))
        return int(datetime.fromisoformat(info["exported"]).timestamp() * 1e9)
    except (ValueError, KeyError, OSError):
        return None


def merge_rescaled(src: Path, dst: Path, since_ns: int | None, home: HomePixels) -> str:
    """Like merge_jsonl, but ratings made in the copy (saved after the export) get their face box
    scaled to this project's pixels. Copies an older merge-back appended unscaled are replaced
    (the file is backed up first). Returns a one-line summary."""
    if not src.exists():
        return f"{dst.name}: not in the copy"
    lines = dst.read_text(encoding="utf-8").splitlines() if dst.exists() else []
    have = {norm(line) for line in lines}
    stale: set[str] = set()
    new: list[str] = []
    how = Counter()
    for line in src.read_text(encoding="utf-8").splitlines():
        raw = norm(line)
        if raw is None:
            continue
        rec = json.loads(line)
        made_in_copy = since_ns is None or int(rec.get("saved_ns") or 0) >= since_ns
        if not made_in_copy:   # exported from here in the first place: already in our pixels
            if raw not in have:
                have.add(raw)
                new.append(line.strip())
            continue
        up, what = home.upscale(rec)
        how[what] += 1
        out = json.dumps(up, ensure_ascii=False)
        if norm(out) != raw and raw in have:
            stale.add(raw)    # an earlier merge-back brought this one over without scaling it
        if norm(out) not in have:
            have.add(norm(out))
            new.append(out)
    if stale:
        backup = dst.with_name(f"{dst.name}.before-merge-{datetime.now():%Y%m%d-%H%M%S}")
        shutil.copy2(dst, backup)
        kept = [line for line in lines if norm(line) not in stale and line.strip()]
        dst.write_text("\n".join(kept + new) + "\n", encoding="utf-8")
    elif new:
        dst.parent.mkdir(parents=True, exist_ok=True)
        existing = "\n".join(lines)
        with open(dst, "a", encoding="utf-8") as fh:
            if existing and not existing.endswith("\n"):
                fh.write("\n")
            fh.write("\n".join(new) + "\n")
    detail = ", ".join(f"{n} {what}" for what, n in how.most_common()) or "none made in the copy"
    return (f"{dst.name}: {len(new)} added (boxes: {detail})"
            + (f"; replaced {len(stale)} unscaled copies from an earlier merge (backup: {backup.name})" if stale else ""))


def cmd_merge_back(args) -> None:
    src = Path(args.portable).resolve()
    if src == ROOT:
        sys.exit("That's this project. Pass the portable copy's folder.")
    if not info_path(src).exists():
        sys.exit(f"{src} doesn't look like a portable copy (no data/export_info.json).")
    info = json.loads(info_path(src).read_text(encoding="utf-8"))
    home = HomePixels(src, int(info.get("max_side", 1024)))
    since_ns = export_time_ns(src)
    added = merge_jsonl(src / "labels" / "labels.jsonl", LABELS / "labels.jsonl")
    for name in BOXED_RATINGS:
        print(merge_rescaled(src / "labels" / name, LABELS / name, since_ns, home))
    merge_jsonl(src / "labels" / "reference_reviews.jsonl", LABELS / "reference_reviews.jsonl")
    skipped = merge_jsonl(src / "labels" / "skipped.jsonl", LABELS / "skipped.jsonl")
    copied = 0
    for p in (src / "labels" / "images").glob("*") if (src / "labels" / "images").exists() else []:
        dst = LABELS / "images" / p.name
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dst)
            copied += 1
    print(f"Merged from {src}: {added} new labels, {skipped} new skips, {copied} label images.")
    print(f"Now {count_lines(LABELS / 'labels.jsonl')} labels in {LABELS / 'labels.jsonl'}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("export", help="make the portable copy")
    p.add_argument("out", help="output folder (outside the project)")
    p.add_argument("--max-side", type=int, default=1024, help="long side of the exported images in pixels")
    p.add_argument("--quality", type=int, default=85, help="JPEG quality")
    p.add_argument("--limit", type=int, default=0, help="only export the first N images (for testing)")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--zip", action="store_true", help="also write <out>.zip next to the folder")
    p.set_defaults(func=cmd_export)

    p = sub.add_parser("merge-back", help="bring labels from a portable copy into this project")
    p.add_argument("portable", help="the portable copy's folder")
    p.set_defaults(func=cmd_merge_back)

    args = ap.parse_args()
    sys.stdout.reconfigure(errors="replace")
    args.func(args)


if __name__ == "__main__":
    main()

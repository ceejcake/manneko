"""Make a smaller, self-contained copy of the project to work on another computer.

  export      Copy the code, the CSVs and the labels, shrink every image (1024 px long side by
              default) and rescale the face boxes in the CSVs to match, bundle the face detector's
              weights, and write setup / start files. Debug overlays, thumbnails, renders and logs
              are left out (the app rebuilds thumbnails on its own).
  merge-back  Run at home: bring labels and skips made in the copy back into this project.

    python export_portable.py export C:/Users/me/face-angle-portable [--zip]
    python export_portable.py merge-back C:/Users/me/face-angle-portable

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
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
LABELS = ROOT / "labels"
HF_HUB = Path.home() / ".cache" / "huggingface" / "hub"
DETECTOR_REPOS = ["models--hysts--anime-face-detector-yolov3", "models--hysts--anime-face-detector-hrnetv2"]

CODE = ["app.py", "estimate_pose.py", "danbooru_pipeline.py", "fit_template.py", "test_synthetic.py", "eval_labels.py", "test_portable.py", "scan_detail.py",
        "render_heads.py", "render_all.py", "eval_renders.py", "export_portable.py",
        # Combined solver + network estimate (2026-12-12): needed by app.py for live estimates.
        "pose_net.py", "pose_fusion.py", "pose_data.py", "landmark_cache.py", "fuse_pose.py", "pose_lab.py",
        "eval_fusion.py", "render_synth.py"]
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

BAT_HEADER = r"""@echo off
cd /d "%~dp0"
rem Use the bundled face detector weights; never try to download them.
set "HF_HUB_CACHE=%~dp0hf_cache\hub"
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
"%PY%" app.py
pause
""",
    "6 - adaptive face height.bat": APP_HEADER + r"""echo Estimating compact facial proportions ...
"%PY%" app.py --adaptive
pause
""",
    "5 - test robust poses.bat": APP_HEADER + r"""echo Testing robust pose refinement on port 8001 ...
"%PY%" app.py --robust --port 8001
pause
""",
    "4 - test weighted poses.bat": APP_HEADER + r"""echo Testing landmark confidence weighting ...
"%PY%" app.py --weighted
pause
""",
    "3 - browse references.bat": APP_HEADER + r""""%PY%" app.py --no-detector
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
  2. Double-click "1 - setup (run once).bat". It installs dependencies in .venv.
     Run setup again after moving the folder to a different PC.

Use
  "2 - label faces.bat"         pose checker + label queue (needs the face detector).
                                Without a GPU each image takes a second or two.
  "3 - browse references.bat"   reference browser only; starts instantly.
  The page opens at http://127.0.0.1:8000/

Bring your labels home
  Copy this whole folder back (or just its labels folder plus export_info.json),
  then on the home computer run:
      python export_portable.py merge-back "<path to this folder>"
  Labels made here point at the smaller images; the angles themselves are unaffected.

What's not included
  Debug overlays, thumbnails (rebuilt automatically), Blender renders, logs,
  data/template_fit (landmark cache in full-size pixels; fit_template.py rebuilds it).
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

    from scan_detail import main as measure_detail
    measure_detail(out / "data")
    print("Copying code, web pages and labels ...", flush=True)
    for name in CODE:
        if (ROOT / name).exists():
            shutil.copy2(ROOT / name, out / name)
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
    for name, text in START_FILES.items():
        (out / name).write_text(text, encoding="utf-8", newline="\r\n")
    (out / "README.txt").write_text(README.format(
        date=datetime.now().strftime("%Y-%m-%d"), source=ROOT, n_images=len(images), max_side=args.max_side,
        n_labels=n_labels), encoding="utf-8")
    (out / "export_info.json").write_text(json.dumps({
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

def merge_jsonl(src: Path, dst: Path) -> int:
    """Append records from src that dst doesn't have yet. Returns how many were added."""
    if not src.exists():
        return 0

    def norm(line: str) -> str | None:
        try:
            return json.dumps(json.loads(line), sort_keys=True, ensure_ascii=False)
        except ValueError:
            return None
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


def cmd_merge_back(args) -> None:
    src = Path(args.portable).resolve()
    if src == ROOT:
        sys.exit("That's this project. Pass the portable copy's folder.")
    if not (src / "export_info.json").exists():
        sys.exit(f"{src} doesn't look like a portable copy (no export_info.json).")
    added = merge_jsonl(src / "labels" / "labels.jsonl", LABELS / "labels.jsonl")
    merge_jsonl(src / "labels" / "quality.jsonl", LABELS / "quality.jsonl")
    merge_jsonl(src / "labels" / "aspects.jsonl", LABELS / "aspects.jsonl")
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

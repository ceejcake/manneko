"""Cache anime-face-detector landmarks for stored face boxes, with test-time passes.

The pose solver only needs the 28 landmarks, so caching them once makes every later
solver experiment instant. For each face this stores several passes of the HRNet
landmark model over the same box:

    pass 0  the stock crop (what estimate_pose.py sees today)
    pass 1  crop rotated so the eye line from pass 0 is level
    pass 2  crop rotated by the eye line from pass 1 (second iteration)
    pass 3  pass 2 rotation, tighter crop (0.85x)
    pass 4  pass 2 rotation, looser crop (1.2x)

All landmarks are returned in original image pixels.

    python -m manneko.pose.landmark_cache library            # every face in data/pose*/results.csv + final.csv
    python -m manneko.pose.landmark_cache labels             # faces in labels/labels.jsonl
    python -m manneko.pose.landmark_cache renders            # data/renders/*/ (detects the face box first)

Outputs: data/landmarks/{library,labels}.npz and data/renders/<set>/landmarks_tta.npz
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from manneko import ROOT

os.environ.setdefault("HF_HUB_CACHE", str(ROOT / "hf_cache/hub"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

SIZE = 256
PADDING = 1.25
EYES = ([11, 12, 13, 14, 15, 16], [17, 18, 19, 20, 21, 22])
N_PASS = 5
PASS_SCALE = (1.0, 1.0, 1.0, 0.85, 1.2)


def read_image(path: Path) -> np.ndarray | None:
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None


def crop_matrix(box, rot_deg: float, scale: float = 1.0) -> np.ndarray:
    """2x3 affine image -> 256 crop: the stock mmpose crop, optionally rotated/scaled about its centre."""
    x0, y0, x1, y1 = [float(v) for v in box[:4]]
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    side = max(x1 - x0, y1 - y0) * PADDING * scale
    m = cv2.getRotationMatrix2D((cx, cy), rot_deg, SIZE / side)
    m[0, 2] += SIZE / 2 - cx
    m[1, 2] += SIZE / 2 - cy
    return m


def eye_roll(kp: np.ndarray) -> float:
    """Roll of the eye line in degrees (clockwise positive), from one 28x3 landmark set."""
    a, b = kp[EYES[0], :2].mean(0), kp[EYES[1], :2].mean(0)
    d = b - a if b[0] >= a[0] else a - b
    return math.degrees(math.atan2(d[1], d[0]))


class Landmarker:
    def __init__(self, device: str | None = None):
        import torch
        from anime_face_detector import get_checkpoint_path
        from anime_face_detector._landmark import (HEAD_TEST_CFG, IMAGE_MEAN, IMAGE_STD,
                                                   load_landmark_model)
        from anime_face_detector._vendor.mmpose import keypoints_from_heatmaps

        self.torch = torch
        self.device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        self.model = load_landmark_model(str(get_checkpoint_path("hrnetv2")), device=self.device)
        self.mean = torch.tensor(IMAGE_MEAN).view(1, 3, 1, 1)
        self.std = torch.tensor(IMAGE_STD).view(1, 3, 1, 1)
        self.decode = keypoints_from_heatmaps
        self.cfg = HEAD_TEST_CFG

    def run(self, crops: list[np.ndarray], mats: list[np.ndarray], batch: int = 96) -> np.ndarray:
        """RGB 256 crops + their image->crop affines -> (N, 28, 3) landmarks in image pixels."""
        torch = self.torch
        out = np.zeros((len(crops), 28, 3), dtype=np.float32)
        for s in range(0, len(crops), batch):
            chunk = np.stack(crops[s:s + batch]).astype(np.float32)
            x = torch.from_numpy(chunk).permute(0, 3, 1, 2).div_(255.0)
            x.sub_(self.mean).div_(self.std)
            with torch.inference_mode():
                heat = self.model._heatmaps(x.to(self.device), True)
            n = len(chunk)
            # Decode into crop pixels (centre 128, scale 256/200), then undo our affine.
            centres = np.full((n, 2), SIZE / 2, dtype=np.float32)
            scales = np.full((n, 2), SIZE / 200, dtype=np.float32)
            preds, vals = self.decode(heat, centres, scales, post_process=self.cfg["post_process"],
                                      kernel=self.cfg["modulate_kernel"])
            for i in range(n):
                inv = cv2.invertAffineTransform(mats[s + i])
                out[s + i, :, :2] = preds[i] @ inv[:, :2].T + inv[:, 2]
                out[s + i, :, 2] = vals[i, :, 0]
        return out

    def passes(self, jobs: list[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
        """[(BGR image, box)] -> landmarks (N, N_PASS, 28, 3) and rotations used (N, N_PASS)."""
        n = len(jobs)
        kps = np.zeros((n, N_PASS, 28, 3), dtype=np.float32)
        rots = np.zeros((n, N_PASS), dtype=np.float32)
        rgb = {}

        def crops_for(p):
            crops, mats = [], []
            for i, (img, box) in enumerate(jobs):
                if id(img) not in rgb:
                    rgb[id(img)] = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                m = crop_matrix(box, float(rots[i, p]), PASS_SCALE[p])
                mats.append(m)
                crops.append(cv2.warpAffine(rgb[id(img)], m, (SIZE, SIZE), flags=cv2.INTER_LINEAR))
            return crops, mats

        kps[:, 0] = self.run(*crops_for(0))
        rots[:, 1] = [eye_roll(k) for k in kps[:, 0]]
        kps[:, 1] = self.run(*crops_for(1))
        rots[:, 2] = [eye_roll(k) for k in kps[:, 1]]
        rots[:, 3] = rots[:, 4] = rots[:, 2]
        # passes 2-4 share a rotation; run them together
        crops, mats = [], []
        for p in (2, 3, 4):
            c, m = crops_for(p)
            crops += c
            mats += m
        out = self.run(crops, mats)
        for j, p in enumerate((2, 3, 4)):
            kps[:, p] = out[j * n:(j + 1) * n]
        return kps, rots


# ---------------------------------------------------------------------------
# Job lists
# ---------------------------------------------------------------------------

def library_faces(data: Path) -> list[tuple[str, str, str]]:
    """(file, face, bbox) identities from both result CSVs and final.csv, in a stable order."""
    seen: dict[tuple[str, str, str], None] = {}
    for path, col in ((data / "pose_fitted/results.csv", "image"), (data / "pose/results.csv", "image"),
                      (data / "final.csv", "file")):
        if path.exists():
            with path.open(encoding="utf8") as fh:
                for r in csv.DictReader(fh):
                    if r.get("bbox"):
                        seen.setdefault((r[col].replace("\\", "/"), str(r["face"]), r["bbox"]))
    return list(seen)


def library_turns(data: Path) -> dict[tuple[str, str, str], int]:
    """(file, face, bbox) -> the turn (degrees) estimate_pose --turns found the face at.

    pose_fitted's reading first, then pose's. A missing column or an empty value is 0, and
    faces in neither CSV are left out (callers treat them as 0)."""
    turns: dict[tuple[str, str, str], int] = {}
    for path in (data / "pose_fitted/results.csv", data / "pose/results.csv"):
        if path.exists():
            with path.open(encoding="utf8") as fh:
                for r in csv.DictReader(fh):
                    if r.get("bbox"):
                        turn = int(float(r["turn"])) if r.get("turn") else 0
                        turns.setdefault((r["image"].replace("\\", "/"), str(r["face"]), r["bbox"]), turn)
    return turns


def run_grouped(lm: Landmarker, groups: list[tuple[Path, list]], chunk: int = 24, threads: int = 6):
    """groups: [(image path, [boxes])]. Yields (group index, kps, rots, (h, w)) with images decoded in threads."""
    with ThreadPoolExecutor(threads) as ex:
        for s in range(0, len(groups), chunk):
            part = groups[s:s + chunk]
            imgs = list(ex.map(lambda g: read_image(g[0]), part))
            jobs, owner = [], []
            for gi, ((_, boxes), img) in enumerate(zip(part, imgs)):
                if img is None:
                    continue
                for b in boxes:
                    jobs.append((img, np.asarray(b, dtype=np.float32)))
                    owner.append(gi)
            kps, rots = lm.passes(jobs) if jobs else (np.zeros((0, N_PASS, 28, 3)), np.zeros((0, N_PASS)))
            owner = np.array(owner, dtype=int)
            for gi, img in enumerate(imgs):
                sel = owner == gi
                shape = img.shape[:2] if img is not None else (0, 0)
                yield s + gi, kps[sel], rots[sel], shape


def do_library(args) -> None:
    data = args.data
    faces = library_faces(data)
    by_file: dict[str, list[int]] = {}
    for i, (f, _, _) in enumerate(faces):
        by_file.setdefault(f, []).append(i)
    files = list(by_file)
    if args.limit:
        files = files[:args.limit]
    groups = [(data / "images" / f, [[float(v) for v in faces[i][2].split()] for i in by_file[f]]) for f in files]
    lm = Landmarker(args.device)
    kps = np.zeros((len(faces), N_PASS, 28, 3), dtype=np.float32)
    rots = np.zeros((len(faces), N_PASS), dtype=np.float32)
    shapes = np.zeros((len(faces), 2), dtype=np.int32)
    start = time.time()
    for n, (gi, k, r, shape) in enumerate(run_grouped(lm, groups), 1):
        idx = by_file[files[gi]]
        if len(k) == len(idx):
            kps[idx], rots[idx], shapes[idx] = k, r, shape
        if n % 500 == 0 or n == len(groups):
            rate = n / (time.time() - start)
            print(f"  {n}/{len(groups)} images  {rate:.1f} img/s  ETA {(len(groups) - n) / rate / 60:.1f} min", flush=True)
    out = data / "landmarks"
    out.mkdir(exist_ok=True)
    np.savez_compressed(out / ("library.npz" if not args.limit else f"library_{args.limit}.npz"),
                        image=np.array([f for f, _, _ in faces]), face=np.array([f for _, f, _ in faces]),
                        bbox=np.array([b for _, _, b in faces]), kps=kps, rots=rots, shape=shapes)
    print(f"{len(faces):,} faces, {int((shapes[:, 0] > 0).sum()):,} with landmarks -> {out}")


def do_labels(args) -> None:
    rows = [json.loads(line) for line in (ROOT / "labels/labels.jsonl").read_text(encoding="utf8").splitlines()
            if line.strip()]
    groups = [(ROOT / "labels" / r["image"], [r["bbox"]]) for r in rows]
    lm = Landmarker(args.device)
    kps = np.zeros((len(rows), N_PASS, 28, 3), dtype=np.float32)
    rots = np.zeros((len(rows), N_PASS), dtype=np.float32)
    shapes = np.zeros((len(rows), 2), dtype=np.int32)
    for gi, k, r, shape in run_grouped(lm, groups):
        if len(k) == 1:
            kps[gi], rots[gi], shapes[gi] = k[0], r[0], shape
    out = args.data / "landmarks"
    out.mkdir(exist_ok=True)
    np.savez_compressed(out / "labels.npz", kps=kps, rots=rots, shape=shapes,
                        rows=np.array([json.dumps(r) for r in rows]))
    print(f"{len(rows)} labels, {int((shapes[:, 0] > 0).sum())} with landmarks -> {out / 'labels.npz'}")


def do_renders(args) -> None:
    import torch
    from anime_face_detector import create_detector

    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    detector = create_detector("yolov3", device=device)
    lm = Landmarker(device)
    sets = args.sets or sorted(p.parent for p in (args.data / "renders").glob("*/labels.csv"))
    for folder in sets:
        with open(folder / "labels.csv", encoding="utf8") as fh:
            labels = list(csv.DictReader(fh))
        files, boxes, groups = [], [], []
        for r in labels:
            img = read_image(folder / r["file"])
            faces = [f for f in detector(img) if f["bbox"][4] >= 0.5] if img is not None else []
            if faces:
                best = max(faces, key=lambda f: f["bbox"][4])
                files.append(r["file"])
                boxes.append(best["bbox"])
                groups.append((folder / r["file"], [best["bbox"][:4]]))
        kps = np.zeros((len(files), N_PASS, 28, 3), dtype=np.float32)
        rots = np.zeros((len(files), N_PASS), dtype=np.float32)
        shapes = np.zeros((len(files), 2), dtype=np.int32)
        for gi, k, r, shape in run_grouped(lm, groups):
            kps[gi], rots[gi], shapes[gi] = k[0], r[0], shape
        truth = {r["file"]: [float(r[a]) for a in ("yaw", "pitch", "roll")] for r in labels}
        np.savez_compressed(folder / "landmarks_tta.npz", image=np.array(files), bbox=np.array(boxes),
                            kps=kps, rots=rots, shape=shapes, truth=np.array([truth[f] for f in files]))
        print(f"{folder.name}: face found in {len(files)}/{len(labels)} frames", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["library", "labels", "renders"])
    ap.add_argument("sets", nargs="*", type=Path, help="render folders (renders mode; default all)")
    ap.add_argument("--data", type=Path, default=ROOT / "data")
    ap.add_argument("--device", default=None)
    ap.add_argument("--limit", type=int, default=0, help="library mode: only the first N images (testing)")
    args = ap.parse_args()
    sys.stdout.reconfigure(errors="replace")
    {"library": do_library, "labels": do_labels, "renders": do_renders}[args.mode](args)


if __name__ == "__main__":
    main()

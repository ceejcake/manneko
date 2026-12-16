"""Cut fixed-size head crops for pose_net (training and library-wide prediction).

Every crop is a 256 px square centred on the face box, 2.3x the box's longer side, so the
whole head and some shoulders are visible and there is room for augmentation.

    python -m manneko.pose.pose_data real      # every stored library face -> data/crops/real.npy  (N,256,256,3 BGR)
    python -m manneko.pose.pose_data labels    # faces in labels/labels.jsonl -> data/crops/labels.npy
    python -m manneko.pose.pose_data synth     # data/synth/<model>/ -> data/crops/synth_<model>.npz (BGRA + angles)
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from manneko.pose import landmark_cache as lc
from manneko import ROOT

SIZE = 256
SPAN = 2.3   # crop side / longer box side


def crop_matrix(box, size: int = SIZE, span: float = SPAN) -> np.ndarray:
    x0, y0, x1, y1 = [float(v) for v in box[:4]]
    side = max(x1 - x0, y1 - y0) * span
    s = size / side
    return np.array([[s, 0, size / 2 - s * (x0 + x1) / 2], [0, s, size / 2 - s * (y0 + y1) / 2]])


def cut(img: np.ndarray, box, border=(127, 127, 127)) -> np.ndarray:
    m = crop_matrix(box)
    interp = cv2.INTER_AREA if m[0, 0] < 1 else cv2.INTER_LINEAR
    return cv2.warpAffine(img, m, (SIZE, SIZE), flags=interp, borderMode=cv2.BORDER_CONSTANT, borderValue=border)


def do_real(args) -> None:
    faces = lc.library_faces(args.data)
    out = args.data / "crops"
    out.mkdir(exist_ok=True)
    arr = np.lib.format.open_memmap(out / "real.npy", mode="w+", dtype=np.uint8, shape=(len(faces), SIZE, SIZE, 3))
    by_file: dict[str, list[int]] = {}
    for i, (f, _, _) in enumerate(faces):
        by_file.setdefault(f, []).append(i)
    files = list(by_file)
    ok = np.zeros(len(faces), dtype=bool)

    def work(f):
        img = lc.read_image(args.data / "images" / f)
        if img is None:
            return f, None
        return f, [cut(img, [float(v) for v in faces[i][2].split()]) for i in by_file[f]]

    start = time.time()
    with ThreadPoolExecutor(8) as ex:
        for n, (f, crops) in enumerate(ex.map(work, files), 1):
            if crops is not None:
                for i, c in zip(by_file[f], crops):
                    arr[i] = c
                    ok[i] = True
            if n % 2000 == 0 or n == len(files):
                print(f"  {n}/{len(files)} images  {n / (time.time() - start):.0f} img/s", flush=True)
    arr.flush()
    # The turn each face was found at (estimate_pose --turns): pose_net predict looks at
    # turned crops upright first. 0 for upright faces and libraries measured without turns.
    known = lc.library_turns(args.data)
    turn = np.array([known.get(k, 0) for k in faces], dtype=np.int16)
    np.savez(out / "real_index.npz", image=np.array([f for f, _, _ in faces]), face=np.array([f for _, f, _ in faces]),
             bbox=np.array([b for _, _, b in faces]), ok=ok, turn=turn)
    print(f"{int(ok.sum()):,}/{len(faces):,} crops -> {out / 'real.npy'}")


def do_labels(args) -> None:
    rows = [json.loads(line) for line in (args.labels / "labels.jsonl").read_text(encoding="utf8").splitlines()
            if line.strip()]
    crops, missing = [], 0
    for r in rows:
        path = args.labels / r["image"]
        img = lc.read_image(path) if path.exists() else None
        missing += img is None
        crops.append(cut(img, r["bbox"]) if img is not None else np.zeros((SIZE, SIZE, 3), np.uint8))
    out = args.data / "crops"
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "labels.npy", np.array(crops))
    # Which label each crop belongs to: rows saved after this cut are detectable.
    (out / "labels_index.json").write_text(json.dumps([r.get("sha1") for r in rows]), encoding="utf8")
    if missing:
        print(f"{missing} label image(s) missing or unreadable: blank crops")
    print(f"{len(crops)} label crops -> {out / 'labels.npy'}")


def composite(rgba: np.ndarray, colour=(235, 235, 235)) -> np.ndarray:
    a = rgba[:, :, 3:].astype(np.float32) / 255
    return (rgba[:, :, :3] * a + np.array(colour, np.float32) * (1 - a)).astype(np.uint8)


def do_synth(args) -> None:
    import torch
    from anime_face_detector import create_detector

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    detector = create_detector("yolov3", device=device)
    out = args.data / "crops"
    out.mkdir(exist_ok=True)
    sets = [p.parent for p in sorted((args.data / args.set).glob("*/labels.csv"))
            if (p.parent / "done").exists() or args.partial]
    for folder in sets:
        target = out / f"{args.set}_{folder.name}.npz"
        if target.exists() and not args.redo:
            continue
        with open(folder / "labels.csv", encoding="utf8") as fh:
            rows = [r for r in csv.DictReader(fh) if (folder / r["file"]).exists()]
        frames, boxes, found = [], [], []
        for r in rows:
            rgba = cv2.imread(str(folder / r["file"]), cv2.IMREAD_UNCHANGED)
            frames.append(rgba)
            eye = np.array([float(r["cx"]), float(r["cy"])])
            px = float(r["eye_px"])
            dets = [f["bbox"] for f in detector(composite(rgba)) if f["bbox"][4] >= 0.5]
            # The face box must sit on the head we aimed the camera at.
            dets = [b for b in dets if np.linalg.norm((b[:2] + b[2:4]) / 2 - eye) < 1.6 * px]
            if dets:
                boxes.append(max(dets, key=lambda b: b[4])[:4])
                found.append(True)
            else:
                boxes.append(np.zeros(4, np.float32))
                found.append(False)
        boxes, found = np.array(boxes, dtype=np.float32), np.array(found)
        ang = np.array([[float(r[a]) for a in ("yaw", "pitch", "roll")] for r in rows], dtype=np.float32)
        eye = np.array([[float(r["cx"]), float(r["cy"])] for r in rows], dtype=np.float32)
        px = float(rows[0]["eye_px"])
        # Frames without a detection (mostly far side views) get a box predicted from the
        # eye position: fit where the detector puts its box relative to the eyes, in head axes.
        from manneko.pose import estimate_pose as ep
        rots = np.array([ep.angles_to_rotation(*a) for a in ang])
        if found.sum() >= 20:
            centre = (boxes[found, :2] + boxes[found, 2:]) / 2
            a_mat = np.concatenate([rots[found][:, 0, :], rots[found][:, 1, :]])
            b_vec = np.concatenate([(centre[:, 0] - eye[found, 0]) / px, (centre[:, 1] - eye[found, 1]) / px])
            offset = np.linalg.lstsq(a_mat, b_vec, rcond=None)[0]
            side = float(np.median(np.max(boxes[found, 2:] - boxes[found, :2], axis=1))) / px
        else:
            offset, side = np.array([0.0, 0.35, 0.3]), 2.6
        for i in np.flatnonzero(~found):
            c = eye[i] + px * (rots[i][:2] @ offset)
            boxes[i] = [c[0] - side * px / 2, c[1] - side * px / 2, c[0] + side * px / 2, c[1] + side * px / 2]
        crops = np.array([cut(f, b, border=(0, 0, 0, 0)) for f, b in zip(frames, boxes)])
        np.savez(target, crops=crops, angles=ang, found=found, boxes=boxes,
                 files=np.array([r["file"] for r in rows]))
        print(f"{folder.name}: {len(rows)} frames, detector found {int(found.sum())} "
              f"(box offset {offset.round(2)}, side {side:.2f} eye distances)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["real", "labels", "synth"])
    ap.add_argument("--data", type=Path, default=ROOT / "data")
    ap.add_argument("--labels", type=Path, default=ROOT / "labels")
    ap.add_argument("--device", default=None)
    ap.add_argument("--set", default="synth", help="synth mode: folder under data/ (synth, synth2)")
    ap.add_argument("--partial", action="store_true", help="synth: also take sets still being rendered")
    ap.add_argument("--redo", action="store_true")
    args = ap.parse_args()
    sys.stdout.reconfigure(errors="replace")
    {"real": do_real, "labels": do_labels, "synth": do_synth}[args.mode](args)


if __name__ == "__main__":
    main()

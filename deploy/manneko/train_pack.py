"""Make the phone training queue for hyoseong.dev/manneko/train and upload it to R2.

The local Keep / skip page (manneko.rater) and pose review (manneko.app) need this PC. The phone
page works from a queue picked here instead, ahead of time:

  * Keep / skip: faces picked the way manneko.rater picks them (scored nearest the site's cutoff,
    taking turns between the sources, any face every 5th turn), from every library. The model
    can't retrain while you rate on the phone, so the whole queue comes from today's scores.
  * Angles: each pose library's "clear" review queue (low pose confidence, enough detail), the
    same faces the pose checker's Review mode asks about.

Every face gets a crop (and Keep / skip faces a small whole image) under train/img/ in the R2
bucket; train/pack.json lists them. The Worker serves both only to a signed-in page (TRAIN_KEY).
Answers come back as train/inbox/*.json; train_import.py writes them into the label files.

    .venv-gpu/Scripts/python.exe deploy/manneko/train_pack.py [--quality 1200] [--angles 400] [--angles-only] [--dry-run]

Making a new queue replaces train/pack.json. Answers already given stay in the inbox, and the
page leaves out faces it has an answer for.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "dist" / "manneko-train"

# This PC's libraries, as in the keep-skip-all launch entry: name, data folder, labels folder.
# Pose review (angles) only where the library has pose results.
LIBRARIES = [
    ("hq", r"C:\Users\ceejc\manneko\data_hq", r"C:\Users\ceejc\manneko\labels_hq"),
    ("danbooru", r"C:\Users\ceejc\manneko-hq\data", r"C:\Users\ceejc\manneko\labels"),
    ("twitter", r"C:\Users\ceejc\manneko\data_twitter", r"C:\Users\ceejc\manneko\labels_twitter"),
]
ANGLE_LIBRARIES = ("danbooru", "hq")   # queue order: pixiv + osu! has diminishing returns (2026-12-16)

CROP_MARGIN = 1.8    # crop side = this x the face box's long side, centred on the box
CROP_MAX = 640       # px; smaller faces stay at their own size (the phone scales them up)
WHOLE_MAX = 960      # px, long side of the whole image shown on "Whole image"
QUALITY = 80         # WebP


def libraries(specs=LIBRARIES):
    from manneko import rater
    return [rater.Library(name, Path(data), Path(labels)) for name, data, labels in specs]


def open_image(lib, ref) -> Image.Image:
    path = lib.refs._image_path(ref["id"], ref.get("file") or "")
    if path is None:
        raise FileNotFoundError(f"{lib.name}: image {ref['id']} not found")
    im = Image.open(path)
    im.load()
    return im.convert("RGB")


def crop_face(im: Image.Image, bbox) -> tuple[Image.Image, list[float]]:
    """A square crop around the face box (clamped to the image), at most CROP_MAX px, and the
    box in the crop's pixels."""
    x0, y0, x1, y1 = bbox
    side = max(x1 - x0, y1 - y0) * CROP_MARGIN
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    left, top = max(0, round(cx - side / 2)), max(0, round(cy - side / 2))
    right, bottom = min(im.width, round(cx + side / 2)), min(im.height, round(cy + side / 2))
    crop = im.crop((left, top, right, bottom))
    s = min(1.0, CROP_MAX / max(crop.size))
    if s < 1:
        crop = crop.resize((round(crop.width * s), round(crop.height * s)), Image.LANCZOS)
    box = [round((x0 - left) * s, 1), round((y0 - top) * s, 1), round((x1 - left) * s, 1), round((y1 - top) * s, 1)]
    return crop, box


def webp(im: Image.Image) -> bytes:
    buf = io.BytesIO()
    im.save(buf, "WEBP", quality=QUALITY, method=4)
    return buf.getvalue()


def pick_quality(libs, n: int) -> list[dict]:
    from manneko import rater
    r = rater.Rater(libs, seed=int(time.time()))
    items = []
    while len(items) < n:
        got = r.next(min(20, n - len(items)))["items"]
        if not got:
            break
        items += got
    return [{"t": "q", "key": it["key"], "lib": it["lib"], "id": it["id"], "qp": it["qp"],
             "origin": it["origin"], "url": it["url"], "artist": it["artist"],
             "characters": it["characters"], "edge": it["edge"]} for it in items]


RANDOM_LIBRARIES = ("danbooru",)   # random (test-set) faces asked first, from these libraries
# The pose round trains on and scores these libraries' labels together (hq round --also).
POSE_LIBRARIES = ("hq", "danbooru")


def pick_angles(libs, n: int, n_random: int = 0) -> list[dict]:
    """Angle faces: first n_random from the random queue (the pose checker's fixed shuffle: an
    unbiased test set that hq round needs 30 of to promote a model, never trained on), then n
    low-confidence ("clear") faces in ANGLE_LIBRARIES order (hq round --also learns from both)."""
    from manneko import app
    pose_libs = [lib for lib in libs if lib.name in ANGLE_LIBRARIES]

    def entry(lib, it, mode):
        # Random faces need not be in the browser library (no ref): the queue row carries enough.
        ref = lib.refs._by_key.get(it["key"]) or {}
        pose = ref if ref else it
        if any(pose.get(k) is None for k in ("yaw", "pitch", "roll")) or len(it.get("bbox") or ()) != 4:
            return None
        return {"t": "a", "mode": mode, "key": f"{lib.name}:{it['key']}", "lib": lib.name, "id": it["id"],
                "file": it["file"], "bbox": [round(float(v), 1) for v in it["bbox"]],
                "pose": {k: round(float(pose[k]), 1) for k in ("yaw", "pitch", "roll")},
                "reasons": ["Random sample (test set)"] if mode == "random" else it["reasons"][1:4],
                "origin": ref.get("origin") or app.source_index(lib.data).get(str(it["id"])) or "danbooru",
                "url": lib.link(ref or {"id": it["id"], "origin": ""}), "artist": it.get("artist") or "",
                "characters": it.get("characters") or ""}

    randoms, clear = [], {}
    for lib in pose_libs:
        queue = app.LabelQueue(lib.data, lib.labels, True)
        queue.library = lib.refs
        if lib.name in RANDOM_LIBRARIES and n_random:
            randoms += [e for it in queue.next("random", n_random)["items"] if (e := entry(lib, it, "random"))]
        clear[lib.name] = [e for it in queue.next("clear", n)["items"] if (e := entry(lib, it, "clear"))]
    taken = {i["key"] for i in randoms}
    ordered = [i for name in ANGLE_LIBRARIES for i in clear.get(name, []) if i["key"] not in taken]
    out = randoms + ordered[:n]
    v4_poses(libs, [i for i in out if i["lib"] in V4_LIBRARIES])
    for i in randoms:
        i["reasons"] = ["Random sample (test set)"]
    return out


def v4_poses(libs, items: list[dict]) -> None:
    """Start each angle face from the v4 network (models/pose_net/v4_step3000.pt, the pose-net-v4
    release) instead of the library's v2 angles. v2 reads turned heads as upright: on the
    low-confidence faces the solver and network often disagree by ~180 deg, and v2 sides with the
    network. v4 looks at hard crops at three more quarter turns and keeps a view only when another
    one agrees (manneko.pose.pose_v4), then fuses with the solver the same way pose_v4.py does.
    Without the checkpoint the v2 angles stay, with a warning."""
    from manneko.pose import pose_fusion as pf, pose_v4
    from manneko.pose import pose_net as pn
    if not (ROOT / "models" / "pose_net" / f"{pose_v4.CHECKPOINT}.pt").exists():
        print(f"WARNING: models/pose_net/{pose_v4.CHECKPOINT}.pt missing: angle faces keep the v2 angles, "
              "which read many turned heads as upright (gh release download pose-net-v4).", flush=True)
        return
    import numpy as np
    import torch
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model = pn.load_model(pose_v4.CHECKPOINT, device)
    by_name = {lib.name: lib for lib in libs}
    changed = 0
    for name in {i["lib"] for i in items}:
        lib = by_name[name]
        mine = [i for i in items if i["lib"] == name]
        with open(lib.data / "pose_fitted" / "results.csv", encoding="utf8") as fh:
            solver = {}
            for r in csv.DictReader(fh):
                solver[(Path(r["image"].replace("\\", "/")).name, int(r["face"]), r["bbox"])] = r
        index = np.load(lib.data / "crops" / "real_index.npz")
        crops = np.load(lib.data / "crops" / "real.npy", mmap_mode="r")
        at = {(Path(str(im)).name, int(f), str(b)): k for k, (im, f, b, ok)
              in enumerate(zip(index["image"], index["face"], index["bbox"], index["ok"])) if ok}
        rows, picks, keep = [], [], []
        for item in mine:
            face = int(item["key"].rsplit("_", 1)[1])
            hits = [(k, r) for k, r in solver.items() if k[0] == Path(item["file"]).name and k[1] == face]
            hit = next(((k, r) for k, r in hits if k in at), None)
            if hit is None:
                continue
            rows.append(hit[1]); picks.append(at[hit[0]]); keep.append(item)
        if not keep:
            continue
        order = np.argsort(picks)   # read the memory-mapped crops in file order
        batch = np.asarray(crops[np.asarray(picks)[order]])[np.argsort(order)]
        angles, gaps, turns, support = pose_v4.predict(model, batch, device, rows)
        for item, row, net, gap, turn, sup in zip(keep, rows, angles, gaps, turns, support):
            f = pf.fuse_v4(row, tuple(float(v) for v in net), float(gap), float(row["det_score"] or 0), int(turn), sup)
            old = item["pose"]
            item["pose"] = {k: round(float(f[k]), 1) for k in ("yaw", "pitch", "roll")}
            item["v2"] = old
            item["estimator"] = "v4"
            item["reasons"] = [r for r in f["reasons"] if r][:3] or item["reasons"]
            changed += pf.gap_deg((old["yaw"], old["pitch"], old["roll"]),
                                  (item["pose"]["yaw"], item["pose"]["pitch"], item["pose"]["roll"])) > 45
        print(f"v4 angles for {len(keep)} of {len(mine)} {name} faces", flush=True)
    print(f"v4 turned {changed} faces by more than 45 deg from the v2 angles", flush=True)


# What a pose round needs before it can promote a model (manneko.pipeline.hq.gate), and how many
# new Keep / skip ratings make a retrain worth it: the queue was picked from the model's scores
# when it was made, and after ~10% more ratings (the model has ~1,000) its edge cases have moved.
ROUND_NEEDS = {"random": 30, "heldout": 20}
# After a round, the next one is worth running once the labels have grown this much (my call: the
# first round's 82 training labels cut held-out error 48 -> 8 deg; the next gain needs a similar
# step in training labels, and the test sets must grow with the new hard faces the new model
# finds, or the gate keeps scoring on the old ones).
NEXT_ROUND_MORE = {"train": 60, "heldout": 15, "random": 10}
# Libraries whose faces start from v4 rather than their own (fused) angles. None since the
# 2026-12-16 joint round: its model beats v4 on both libraries' test labels (Danbooru held-out
# 14.7 deg vs v4 17.7, random 9.7 vs 9.9; pixiv + osu! held-out 7.8 vs 8.1).
V4_LIBRARIES = ()
QUALITY_RETRAIN_AFTER = 100


def round_progress(lib, items) -> dict:
    """Where hq round stands for this library, and which split each queued face's label would
    land in. Mirrors hq.assign_splits: an image near a held-out (or random) one goes with it,
    near a training one goes to training, else sha1 % 5 == 0 is held out; random-queue labels
    are random. Faces are taken in queue order, as if each gets labelled."""
    import hashlib
    from manneko.pipeline import hq
    assigned = {k: dict(v) for k, v in hq.load_split(lib.labels / "split.json").get("assigned", {}).items()}
    rows = hq.read_labels(lib.labels)
    hq.assign_splits(rows, hq.label_hashes(rows, lib.labels, assigned), {"assigned": assigned})
    latest = {}
    for r in rows:
        key = (r.get("source") or {}).get("key")
        if key and r.get("sha1") in assigned:
            latest[key] = assigned[r["sha1"]]["split"]
    base = {kind: sum(v == kind for v in latest.values()) for kind in ("train", "heldout", "random")}
    for item in items:
        path = lib.refs._image_path(item["id"], item.get("file") or "")
        data = path.read_bytes() if path else None
        img = hq.read_image(path) if data else None
        if img is None:
            continue
        sha, h = hashlib.sha1(data).hexdigest(), hq.dhash(img)
        if sha not in assigned:
            kind = "random" if item.get("mode") == "random" else None
            for want in (("heldout", "random"), ("train",)):
                if kind is None and any(e["split"] in want and hq.hamming(h, e["hash"]) <= hq.SPLIT_DIST
                                        for e in assigned.values()):
                    kind = "heldout" if want[0] == "heldout" else "train"
            assigned[sha] = {"hash": h, "split": kind or ("heldout" if int(sha[:8], 16) % 5 == 0 else "train")}
        item["split"] = assigned[sha]["split"]
    return {"base": base, "labeled": sorted(f"{lib.name}:{k}" for k in latest)}


def pose_progress(by_name, items) -> dict:
    """round_progress over POSE_LIBRARIES, pooled the way hq round pools them; the stop point
    comes from the last round (kept in the pixiv + osu! split.json)."""
    from manneko.pipeline import hq
    out = {"base": {"train": 0, "heldout": 0, "random": 0}, "labeled": []}
    for name in POSE_LIBRARIES:
        part = round_progress(by_name[name], [i for i in items if i["lib"] == name])
        out["labeled"] += part["labeled"]
        for k, v in part["base"].items():
            out["base"][k] += v
    rounds = hq.load_split(by_name["hq"].labels / "split.json").get("rounds") or []
    needs = dict(ROUND_NEEDS)
    if rounds:   # the minimum is met already: stop when the labels have grown enough since then
        last = rounds[-1]["counts"]
        if "libraries" not in rounds[-1]:   # the last round was pixiv + osu! only: start over
            last = {}
        needs = {k: max(ROUND_NEEDS.get(k, 0), last.get(k, 0) + more) for k, more in NEXT_ROUND_MORE.items()}
    out.update(needs=needs, rounds=len(rounds))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quality", type=int, default=1200, help="Keep / skip faces to queue")
    ap.add_argument("--angles", type=int, default=400, help="low-confidence faces to queue for angle review")
    ap.add_argument("--random", type=int, default=15,
                    help="random-queue (test set) faces of RANDOM_LIBRARIES, asked first")
    ap.add_argument("--dry-run", action="store_true", help="make the files; upload nothing")
    ap.add_argument("--angles-only", action="store_true",
                    help="keep the current queue's Keep / skip faces as they are; pick the angle faces again")
    args = ap.parse_args()
    sys.stdout.reconfigure(errors="replace")

    libs = libraries()
    by_name = {lib.name: lib for lib in libs}
    t = time.time()
    if args.angles_only:
        quality = json.loads((OUT / "pack.json").read_text(encoding="utf8"))["items"]
    else:
        quality = pick_quality(libs, args.quality)
    angles = pick_angles(libs, args.angles, args.random)
    print(f"Picked {len(quality)} Keep / skip faces and {len(angles)} angle faces ({time.time() - t:.0f} s)", flush=True)

    img_dir = OUT / "img"
    img_dir.mkdir(parents=True, exist_ok=True)

    def make(item):
        if args.angles_only and item["t"] == "q":
            return item   # made with the queue it came from
        lib = by_name[item["lib"]]
        local = item["key"].split(":", 1)[1]
        ref = lib.refs._by_key.get(local)
        if item.get("mode") == "random" and not ref:   # a random face outside the browser library
            ref = {"id": item["id"], "file": item["file"], "bbox": item["bbox"]}
        if not ref or len(ref.get("bbox") or ()) != 4:
            return None
        im = open_image(lib, ref)
        crop, box = crop_face(im, ref["bbox"])
        name = f"{item['lib']}_{local}.webp"
        (img_dir / name).write_bytes(webp(crop))
        item.update(crop=name, box=box, size=[crop.width, crop.height])
        # What train_import.py checks the answer against: the face may have moved since.
        item["bbox"] = [round(float(v), 1) for v in ref["bbox"]]
        if item["t"] == "q":
            whole = f"{item['lib']}_{ref['id']}_w.webp"
            s = min(1.0, WHOLE_MAX / max(im.size))
            if not (img_dir / whole).exists():
                small = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS) if s < 1 else im
                (img_dir / whole).write_bytes(webp(small))
            item.update(whole=whole, wbox=[round(v * s, 1) for v in ref["bbox"]],
                        wsize=[round(im.width * s), round(im.height * s)])
        return item

    with ThreadPoolExecutor(8) as ex:
        made = list(ex.map(make, quality + angles))
    items = [i for i in made if i]
    print(f"Images for {len(items)} faces in {img_dir} ({len(made) - len(items)} left out: face gone)", flush=True)

    progress = {"quality": {"retrain_after": QUALITY_RETRAIN_AFTER}}
    mine = [i for i in items if i["t"] == "a" and i["lib"] in POSE_LIBRARIES]
    progress["pose"] = pose_progress(by_name, mine)
    print(f"pose round so far: {progress['pose']['base']} (stop at {progress['pose']['needs']}); queued "
          f"faces by split: {dict(__import__('collections').Counter(i.get('split') for i in mine))}", flush=True)
    pack = {"made": time.strftime("%Y-%m-%d %H:%M"), "made_ns": time.time_ns(), "progress": progress,
            "items": [i for i in items if i["t"] == "q"], "angles": [i for i in items if i["t"] == "a"]}
    (OUT / "pack.json").write_text(json.dumps(pack, separators=(",", ":")), encoding="utf8")
    # Every queue made is kept: train_import.py looks faces up in all of them.
    (OUT / "packs").mkdir(exist_ok=True)
    (OUT / "packs" / f"{pack['made_ns']}.json").write_text(json.dumps(pack, separators=(",", ":")), encoding="utf8")
    names = sorted({i["crop"] for i in items} | {i["whole"] for i in items if i.get("whole")})
    size = sum((img_dir / n).stat().st_size for n in names) / 2**20
    print(f"{len(names)} images, {size:.0f} MB; queue in {OUT / 'pack.json'}", flush=True)
    if args.dry_run:
        return

    import upload_r2
    env = upload_r2.load_env()
    done_path = OUT / "uploaded.txt"
    done = set(done_path.read_text(encoding="utf8").split()) if done_path.exists() else set()
    todo = [n for n in names if n not in done]
    lock = __import__("threading").Lock()

    def send(name):
        upload_r2.put(env, f"train/img/{name}", (img_dir / name).read_bytes(), "image/webp")
        with lock, done_path.open("a", encoding="utf8") as fh:
            fh.write(name + "\n")

    with ThreadPoolExecutor(8) as ex:
        for i, _ in enumerate(ex.map(send, todo), 1):
            if i % 200 == 0:
                print(f"  uploaded {i}/{len(todo)}", flush=True)
    upload_r2.put(env, "train/pack.json", (OUT / "pack.json").read_bytes(), "application/json")
    print(f"Uploaded {len(todo)} new images and train/pack.json", flush=True)


if __name__ == "__main__":
    main()

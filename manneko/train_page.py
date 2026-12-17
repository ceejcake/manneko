"""The phone training page's Angles screen, served from this PC's libraries.

web/train.html is the page behind hyoseong.dev/manneko/train. There the queue is packed ahead
of time (deploy/manneko/train_pack.py) and the answers are imported later (train_import.py).
Here the same page asks this server instead, so every local pose correction looks and works
like the phone one:

    api/pack    the queue, built on request: ?queue=clear|uncertain|hard|random|repeat, or
                ?review=<key> for one face of the reference browser
    img/...     the same square face crops train_pack.py cuts
    api/save    each answer written straight into the label files (labels.jsonl, skipped.jsonl,
                or repeats.jsonl for a blind repeat)

Nothing is kept between requests: an answer names its face and queue, and the face is looked
up again when it is saved.
"""

from __future__ import annotations

import hashlib
import threading
import time
from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np

from manneko.pipeline import hq
from manneko.pose import repeats

AXES = ("yaw", "pitch", "roll")
# As deploy/manneko/train_pack.py, so a face looks the same here and on the phone.
CROP_MARGIN = 1.8    # crop side = this x the face box's long side, centred on the box
CROP_MAX = 640       # px; smaller faces stay at their own size
BATCH = 24           # faces per request; the page asks again when it runs out
QUEUES = [("clear", "Low confidence"), ("uncertain", "All detail"), ("hard", "Hardest"),
          ("random", "Random"), ("repeat", "Blind repeat")]
EMPTY = {
    "repeat": "Every blind repeat is saved. Score them with python -m manneko.eval.eval_repeats.",
    "direct": "Review saved. Return to the reference browser to see your correction.",
}


def crop_face(img: np.ndarray, bbox):
    """A square crop around the face box (clamped to the image), at most CROP_MAX px, and the
    box in the crop's pixels. Same geometry as train_pack.crop_face."""
    h, w = img.shape[:2]
    x0, y0, x1, y1 = (float(v) for v in bbox)
    side = max(x1 - x0, y1 - y0) * CROP_MARGIN
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    left, top = max(0, round(cx - side / 2)), max(0, round(cy - side / 2))
    right, bottom = min(w, round(cx + side / 2)), min(h, round(cy + side / 2))
    if right - left < 2 or bottom - top < 2:
        return None
    crop = img[top:bottom, left:right]
    s = min(1.0, CROP_MAX / max(crop.shape[:2]))
    if s < 1:
        crop = cv2.resize(crop, (round(crop.shape[1] * s), round(crop.shape[0] * s)), interpolation=cv2.INTER_AREA)
    box = [round((x0 - left) * s, 1), round((y0 - top) * s, 1), round((x1 - left) * s, 1), round((y1 - top) * s, 1)]
    return crop, box


class TrainPage:
    def __init__(self, service, queue):
        self.service, self.queue = service, queue
        self.name = queue.labels_path.parent.name      # this library, as in an answer's key
        self._crops: OrderedDict[str, tuple[bytes, list, list]] = OrderedDict()
        self._origins = None    # image id -> pixiv / osu / twitter, for faces outside the browser
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ faces

    def _face(self, local: str) -> dict | None:
        """A face of this library by key: the browser's reference when it has one (its angles
        are the ones on screen there), else the label queue's row."""
        library = self.queue.library
        library.refs()
        ref = library._by_key.get(local)
        with self.queue._lock:
            row = self.queue._load().get(local)
        face = ref or row
        if not face or len(face.get("bbox") or ()) != 4:
            return None
        pose = None
        if all(face.get(k) is not None for k in AXES):
            pose = {k: round(float(face[k]), 1) for k in AXES}
        more = row or {}
        if self._origins is None:
            self._origins = hq.source_index(self.queue.results_path.parents[1])
        return {"key": local, "id": face["id"], "face": int(local.rsplit("_", 1)[1]),
                "file": face.get("file") or "", "bbox": [float(v) for v in face["bbox"]], "pose": pose,
                "origin": face.get("origin") or self._origins.get(str(face["id"])) or "danbooru",
                "url": face.get("url") or "",
                "artist": face.get("artist") or more.get("artist") or "",
                "characters": face.get("characters") or more.get("characters") or "",
                "in_library": ref is not None}

    def _repeat(self, library: str, local: str):
        lib = self.queue._repeat_library(library)
        return lib, repeats.first_labels(lib).get(local)

    # ------------------------------------------------------------------ crops

    def _crop(self, name: str):
        """(JPEG bytes, face box in the crop, crop size) for an img/ name, or None.
        <library>/<key>.jpg is cut from the library image; repeat/<library>/<key>.jpg from
        the picture saved with the first label."""
        with self._lock:
            if name in self._crops:
                self._crops.move_to_end(name)
                return self._crops[name]
        parts = name.removesuffix(".jpg").split("/")
        path = bbox = None
        if len(parts) == 3 and parts[0] == "repeat":
            try:
                lib, first = self._repeat(parts[1], parts[2])
            except ValueError:
                return None
            if first:
                path, bbox = lib.labels / first["row"]["image"], first["row"]["bbox"]
        elif len(parts) == 2 and parts[0] == self.name:
            face = self._face(parts[1])
            if face:
                path, bbox = self.queue.library._image_path(face["id"], face["file"]), face["bbox"]
        if not path or not Path(path).is_file():
            return None
        img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
        cut = crop_face(img, bbox) if img is not None else None
        if cut is None:
            return None
        crop, box = cut
        ok, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if not ok:
            return None
        made = buf.tobytes(), box, [crop.shape[1], crop.shape[0]]
        with self._lock:
            self._crops[name] = made
            while len(self._crops) > 200:
                self._crops.popitem(last=False)
        return made

    def image(self, name: str):
        made = self._crop(name)
        return made and made[0]

    # ------------------------------------------------------------------ queue

    def _item(self, local: str, mode: str, reasons=(), start=None, confidence=None) -> dict | None:
        face = self._face(local)
        name = f"{self.name}/{local}.jpg"
        made = self._crop(name) if face else None
        if not made:
            return None
        item = {"t": "a", "mode": mode, "key": f"{self.name}:{local}", "lib": self.name, "id": face["id"],
                "bbox": [round(v, 1) for v in face["bbox"]],
                # No estimate (too few landmarks): the head starts facing front.
                "pose": face["pose"] or dict.fromkeys(AXES, 0.0), "reasons": list(reasons)[:3],
                "origin": face["origin"], "url": face["url"], "artist": face["artist"],
                "characters": face["characters"], "crop": name, "box": made[1], "size": made[2]}
        if start:
            item.update(start={k: float(start[k]) for k in AXES}, confidence=confidence)
        return item

    def _repeat_items(self, n: int) -> list[dict]:
        with self.queue._lock:
            todo, _ = repeats.plan(self.queue.repeat_libraries)
        items = []
        for f in todo[:n]:
            name = f"repeat/{f['library']}/{f['key']}.jpg"
            made = self._crop(name)
            if made:
                # blind: no pose in the item. Its only hint is the estimated roll, so the picture
                # can stand upright; yaw and pitch start from nothing (repeats.start_roll).
                items.append({"t": "a", "mode": "repeat", "blind": True, "key": f"repeat:{f['library']}:{f['key']}",
                              "roll": repeats.start_roll(f["row"]),
                              "lib": f["library"], "id": (f["row"].get("source") or {}).get("id"),
                              "origin": f["origin"], "reasons": [], "url": "", "artist": "", "characters": "",
                              "crop": name, "box": made[1], "size": made[2]})
        return items

    def tally(self, mode: str) -> str:
        if mode == "direct":
            return ""
        s = self.queue.next(mode, 0)["stats"]
        if mode == "repeat":
            r = s["repeat"]
            return (f"Blind repeats: {r['saved']} of {r['target']} saved"
                    + (f" · {r['cannot_tell']} cannot tell" if r["cannot_tell"] else ""))
        if s.get("review_count") is not None:
            return f"{s['review_count']:,} left in this filter · {s['reviewed']} low-confidence labels saved"
        return (f"Labeled {s['hard']} hard · {s['random']} test set · {s['skipped']} skipped · "
                f"{s['remaining']:,} of {s['total']:,} faces left")

    def pack(self, params: dict) -> dict:
        """What the page's api/pack answers: {"pack": ..., "done": {}}. `params` as parse_qs gives them."""
        review = (params.get("review") or [None])[0]
        mode = "direct" if review else (params.get("queue") or ["clear"])[0]
        if review:
            got = self.queue.direct(review)
            if not got:
                raise ValueError("Reference missing or reserved for testing.")
            item = self._item(review, "direct", got["reasons"][1:], got.get("correction"), got.get("human_confidence"))
            angles = [item] if item else []
        elif mode == "repeat":
            angles = self._repeat_items(BATCH)
        else:
            if mode not in dict(QUEUES):
                raise ValueError(f"Unknown queue {mode!r}.")
            picked = self.queue.next(mode, BATCH)["items"]
            # "Low pose confidence" leads the review queues' reasons; the page says it already.
            angles = [i for it in picked
                      if (i := self._item(it["key"], mode, it["reasons"][mode in ("clear", "uncertain"):]))]
        local = {"queue": mode, "queues": [{"id": k, "label": v} for k, v in QUEUES], "tally": self.tally(mode),
                 "empty": EMPTY.get(mode, "No more faces in this queue.")}
        return {"pack": {"made": time.strftime("%Y-%m-%d %H:%M"), "local": local, "progress": {},
                         "items": [], "angles": angles},
                "done": {}}

    # ------------------------------------------------------------------ answers

    def _estimator(self) -> str:
        fitted = self.queue.fitted
        table = Path(fitted).parent.name.removeprefix("pose_") if fitted else "solver"
        return f"{table} library (local review)"   # the phone import writes "... (phone review)"

    def _save_repeat(self, a: dict, local_key: str) -> str:
        library, _, local = local_key.partition(":")
        lib = self.queue._repeat_library(library)
        skip = a.get("skip") is True
        with self.queue._lock:
            out = repeats.save(lib, {"key": local, "label": a.get("label"), "cannot_tell": skip,
                                     "human_confidence": a.get("confidence"), "view": a.get("view"),
                                     "start": a.get("start"),
                                     "tool": "train-page"})
        first = " / ".join(f"{out['first']['label'][k]:+.1f}°" for k in AXES)
        if skip:
            return f"Saved “cannot tell” · first label {first}"
        return f"Repeat saved · {out['difference']:.1f}° from your first label {first}"

    def _save_face(self, a: dict, local: str, mode: str) -> str:
        if mode not in ("clear", "uncertain", "hard", "random", "direct"):
            raise ValueError("Unknown queue.")
        face = self._face(local)
        if not face:
            raise ValueError("This face is no longer in the collection.")
        source = {"key": local, "id": face["id"], "face": face["face"], "mode": mode, "via": "train-page",
                  "reasons": [str(r) for r in a.get("reasons") or ()][:4]}
        if a.get("skip") is True:
            self.queue.skip({"source": source, "note": ""})
            return f"Skipped #{face['id']}"
        path = self.queue.library._image_path(face["id"], face["file"])
        data = path.read_bytes() if path else None
        if not data:
            raise ValueError("The image of this face is missing.")
        if isinstance(a.get("view"), (int, float)):
            source["view"] = a["view"]      # how far the picture was turned on screen
        payload = {"sha1": hashlib.sha1(data).hexdigest(), "face": face["face"], "bbox": face["bbox"],
                   "predicted": face["pose"], "label": a.get("label"), "human_confidence": a.get("confidence"),
                   "note": "", "source": source}
        # A browser face: refuses one reserved for testing and records what the browser showed.
        self.queue.validate_review(payload)
        self.service.save_label(payload, (data, path.name), estimator=self._estimator())
        return f"Saved #{face['id']} · face {face['face'] + 1}"

    def save(self, body: dict) -> dict:
        """What the page's api/save answers. An answer that no longer fits its face is left out
        and named in the note; the others are saved, so one stale face cannot block the rest."""
        answers = body.get("answers") if isinstance(body, dict) else None
        if not isinstance(answers, list) or not answers:
            raise ValueError("Bad batch.")
        note, left_out, mode = "", [], None
        for a in answers:
            if not isinstance(a, dict) or a.get("t") != "a" or not isinstance(a.get("key"), str) or a.get("undo"):
                continue
            key, mode = a["key"], a.get("mode")
            try:
                if key.startswith("repeat:"):
                    mode = "repeat"
                    note = self._save_repeat(a, key[len("repeat:"):])
                else:
                    name, _, local = key.partition(":")
                    if name != self.name:
                        raise ValueError("This face belongs to another library.")
                    note = self._save_face(a, local, mode)
            except ValueError as e:
                left_out.append(f"{key}: {e}")
        out = {"ok": True, "note": note, "left_out": left_out}
        if left_out:
            out["note"] = f"Not saved: {left_out[-1]}"
        if mode in dict(QUEUES):
            out["tally"] = self.tally(mode)
        return out

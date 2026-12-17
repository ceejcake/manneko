"""Local web app for anime head pose.

  /             Pose checker: upload an image, see the estimated pose as a sphere or
                Loomis head over the drawing, correct it and save labels.
  /browse.html  Reference browser: rotate a head and see references at that angle,
                read from data/final.csv (made by danbooru_pipeline.py select).

    python -m manneko.app [--port 8000] [--data data] [--no-detector] [--no-browser]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import re
import sys
import threading
import time
import webbrowser
from collections import Counter, OrderedDict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote

import cv2
import numpy as np

from manneko.pose import estimate_pose as ep
from manneko.pose import repeats
from manneko.train_page import TrainPage
from manneko.pose import yaw_calibration
from manneko.pipeline.hq import source_index
from manneko.pipeline.layout import excluded_ids
from manneko.pipeline.haruka import expression_index
from manneko import ROOT

WEB_DIR = ROOT / "web"
LABEL_DIR = ROOT / "labels"
MAX_UPLOAD_BYTES = 40 * 1024 * 1024
CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".png": "image/png",
    ".ico": "image/x-icon",
    ".svg": "image/svg+xml",
    ".woff2": "font/woff2",
}


class PoseService:
    def __init__(self, detector, template: dict, min_score: float, min_face_score: float,
                 focal_scale: float, *, weighted=False, robust=False, adaptive=False, network=None,
                 turns=False, fusion_sources=None):
        # network: (model, device) from pose_net.load_model, or None for the solver alone.
        # turns: also look for upside-down and sideways faces (estimate_pose --turns).
        self.network = network
        self.fusion_sources = fusion_sources or {}
        self.turns = turns
        self.adaptive = adaptive
        self.robust = robust
        self.weighted = weighted
        self.detector = detector
        self.template = template
        self.template_id = hashlib.sha256(json.dumps(template, sort_keys=True).encode()).hexdigest()[:16]
        self.min_score = min_score
        self.min_face_score = min_face_score
        self.focal_scale = focal_scale
        self._detector_lock = threading.Lock()
        self._label_lock = threading.Lock()
        # Recent uploads, so a label can be saved without re-uploading the image.
        self._uploads: OrderedDict[str, tuple[bytes, str]] = OrderedDict()

    def analyze(self, data: bytes, filename: str) -> dict:
        if self.detector is None:
            raise ValueError("The detector isn't loaded (server started with --no-detector).")
        img = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Could not decode the image.")

        sha1 = hashlib.sha1(data).hexdigest()
        self._uploads[sha1] = (data, filename)
        while len(self._uploads) > 20:
            self._uploads.popitem(last=False)

        with self._detector_lock:
            if self.turns:
                faces = ep.detect_faces(self.detector, img, True, self.min_face_score,
                                        landmark_min_score=self.min_score)
            else:
                faces = self.detector(img)

        h, w = img.shape[:2]
        K = ep.camera_matrix(w, h, self.focal_scale)
        out, face_turns = [], []
        for face in faces:
            bbox = face["bbox"]
            det_score = float(bbox[4]) if len(bbox) > 4 else 1.0
            if det_score < self.min_face_score:
                continue
            turn = face.get("turn", 0)
            # A turned face is solved in the picture it was found in (as estimate_pose's _analyze),
            # then its points and pose are mapped back to the uploaded picture.
            view_K = ep.camera_matrix(face["view"].shape[1], face["view"].shape[0], self.focal_scale) if turn else K
            pts = ep.semantic_points(face["keypoints"], self.min_score)
            pose = ep.solve_pose(pts, self.template, view_K, weighted=self.weighted, robust=self.robust,
                                 adaptive=self.adaptive)
            h_yaw, h_roll = ep.heuristic_angles(pts, self.template)
            keypoints = face["keypoints"]
            if turn:
                pose = ep.pose_back(pose, turn) if pose else None
                h_yaw, h_roll = ep.heuristic_back(h_yaw, h_roll, turn)
                keypoints = ep.points_back(keypoints, turn, w, h)
                pts = {name: (ep.points_back(p[None], turn, w, h)[0], score) for name, (p, score) in pts.items()}
            weights = {}
            if pose and (self.robust or "height" in pose):
                weights = pose["weights"]
            elif self.weighted:
                weights = {name: min(1., max(0., score)) for name, (_, score) in pts.items()}
            entry = {
                "bbox": [float(v) for v in bbox[:4]],
                "det_score": det_score,
                "keypoints": keypoints.astype(float).tolist(),
                "robust": self.robust,
                "weights": weights,
                "points": {name: p.tolist() for name, (p, _) in pts.items()},
                "heuristic": {"yaw": h_yaw, "roll": h_roll},
                "pose": None,
            }
            if pose is not None:
                entry["pose"] = {
                    "yaw": pose["yaw"],
                    "pitch": pose["pitch"],
                    "roll": pose["roll"],
                    "rel_error": pose["rel_error"],
                    "ambiguous": bool(pose["ambiguous"]),
                    "n_points": pose["n_points"],
                    "R": cv2.Rodrigues(pose["rvec"])[0].tolist(),
                    "t": pose["tvec"].ravel().tolist(),
                }
            if pose and "height" in pose:
                entry["height"] = pose["height"]
                entry["template"] = ep.scaled_template(self.template, pose["height"])
            if self.turns:
                entry["turn"] = turn
            out.append(entry)
            face_turns.append(turn)

        if self.network is not None and out:
            self._combine(img, out, face_turns if any(face_turns) else None,
                          adaptive_origin=self.fusion_sources.get(Path(filename).stem))

        return {
            "sha1": sha1,
            "width": w,
            "height": h,
            "K": K.tolist(),
            "template": {k: list(v) for k, v in self.template.items()},
            "faces": out,
        }

    def _combine(self, img, entries, face_turns=None, *, adaptive_origin=None) -> None:
        """Second opinion from the pose network, then one combined pose per face (pose_fusion).

        The combined angles replace entry["pose"]'s yaw/pitch/roll, so the checker starts from
        them; the solver's and the network's own angles are kept beside it for display.
        face_turns: per entry, the turn the face was found at (--turns), or None.
        """
        from manneko.pose import pose_data
        from manneko.pose import pose_fusion
        from manneko.pose import pose_net

        model, device = self.network
        crops = np.stack([pose_data.cut(img, e["bbox"]) for e in entries])
        rows = []
        for e in entries:
            solver = e["pose"]
            row = None
            if solver is not None:
                row = dict(yaw=solver["yaw"], pitch=solver["pitch"], roll=solver["roll"], n_points=solver["n_points"],
                           rel_error=solver["rel_error"], ambiguous=solver["ambiguous"],
                           heur_yaw=e["heuristic"]["yaw"] or "", det_score=e["det_score"])
                e["solver"] = {k: solver[k] for k in AXES}
            rows.append(row)
        with self._detector_lock:
            if USE_V4:
                from manneko.pose import pose_v4
                angles, gaps, turns, support = pose_v4.predict(model, crops, device, rows)
            else:
                rots, gaps, agreement = pose_net.predict(
                    model, crops, device, for_fusion=True,
                    multiview=CALIBRATION.multiview if CALIBRATION else None,
                    turn_deg=None if face_turns is None else np.array(face_turns))
                angles = pose_net.matrix_to_angles_np(rots)
        for i, (e, row, net, gap) in enumerate(zip(entries, rows, angles, gaps)):
            solver = e["pose"]
            if USE_V4:
                fused = pose_fusion.fuse_v4(row, net, gap, e["det_score"], turns[i], support[i])
            else:
                fused = pose_fusion.fuse(row, net, gap, det_score=e["det_score"],
                                         agreement_net=agreement[i] if agreement is not None else None,
                                         adaptive_origin=adaptive_origin)
            e["network"] = dict(zip(AXES, (float(v) for v in net)), flip_gap=float(gap))
            e["combined"] = {k: fused[k] for k in ("conf", "source", "gap", "reasons")}
            if solver is None:
                # Landmarks gave no pose: the page places the head from the face box.
                e["pose"] = {"rel_error": None, "ambiguous": False, "n_points": len(e["points"]), "R": None, "t": None}
            e["pose"].update({k: fused[k] for k in AXES})

    def save_label(self, payload: dict, verified_image=None, estimator=None) -> int:
        """estimator: what "predicted" came from when it was not a live estimate of this server
        (the training page starts from the library's saved angles)."""
        confidence = payload.get("human_confidence")
        if confidence is not None and (type(confidence) is not int or not 1 <= confidence <= 10):
            raise ValueError("Angle confidence must be a whole number from 1 to 10.")
        if not valid_angles(payload.get("label")):
            raise ValueError("Check the three angles before saving.")
        sha1 = str(payload.get("sha1", ""))
        upload = self._uploads.get(sha1) or verified_image
        if upload is None:
            raise ValueError("Image is no longer cached on the server; re-upload it and try again.")
        data, filename = upload
        ext = Path(filename).suffix.lower()
        if ext not in ep.IMAGE_EXTS:
            ext = ".png"

        named = estimator
        estimator = "solver"
        if named:
            estimator = named
        elif self.network:
            estimator = "solver+network-v4" if USE_V4 else "solver+network"
            if CALIBRATION:
                estimator = f"solver+network-{CALIBRATION.checkpoint}"
                if CALIBRATION.multiview:
                    estimator += "-multi"
                if CALIBRATION.adaptive_fusion:
                    estimator += "-adaptive"

        record = {
            "sha1": sha1,
            "filename": filename,
            "image": f"images/{sha1}{ext}",
            "face": payload.get("face"),
            "bbox": payload.get("bbox"),
            "predicted": payload.get("predicted"),
            "template_id": self.template_id,
            # What "predicted" came from: the label starts there, so it leans toward it.
            "estimator": estimator,
            "adaptive": self.adaptive,
            "weighted": self.weighted,
            "robust": self.robust,
            "focal_scale": self.focal_scale,
            "label": payload.get("label"),
            "human_confidence": confidence,
            "note": payload.get("note", ""),
        }
        if payload.get("source"):
            record["saved_ns"] = time.time_ns()
            record["source"] = payload["source"]  # dataset face from the label queue
        with self._label_lock:
            (LABEL_DIR / "images").mkdir(parents=True, exist_ok=True)
            image_path = LABEL_DIR / record["image"]
            if not image_path.exists():
                image_path.write_bytes(data)
            with open(LABEL_DIR / "labels.jsonl", "a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            with open(LABEL_DIR / "labels.jsonl", encoding="utf-8") as fh:
                return sum(1 for line in fh if line.strip())


def fitted_rows(path):
    """Keep original queue identities even when detector ordering changed between runs."""
    if not path or not path.exists():
        return {}
    with path.open(encoding="utf8") as fh:
        return {(r["image"], r["face"], r["bbox"]): r for r in csv.DictReader(fh)
                if all(r[k] for k in ("yaw", "pitch", "roll"))}


def match_rounded_boxes(poses, rows):
    """Resolve one-pixel rounding differences between Danbooru exports in the browser."""
    by_face = {}
    for (file, face, box), pose in poses.items():
        key = file, face
        # Never choose between different boxes under the same ID.
        by_face[key] = None if key in by_face else (box, pose)
    for row in rows:
        key = row["file"], row["face"]
        box = row["bbox"]
        match = by_face.get(key)
        if match and (*key, box) not in poses:
            a, b = box.split(), match[0].split()
            if len(a) == len(b) == 4 and all(abs(float(x) - float(y)) <= 1 for x, y in zip(a, b)):
                poses[(*key, box)] = match[1]


SOLVER_ONLY = False  # --solver-only: ignore data/pose_v2 and use the landmark solver's table
USE_V4 = False
CALIBRATION = None


def image_directory(data_dir):
    return Path(os.environ.get("MANNEKO_IMAGES") or data_dir / "images")


def template_file(data_dir):
    """The fitted template for a library: its own template_fitted.json, else the Danbooru
    library's (the HQ library is measured with data/template_fitted.json), else None."""
    for path in (Path(data_dir) / "template_fitted.json", ROOT / "data" / "template_fitted.json"):
        if path.exists():
            return path
    return None


def fitted_path(data_dir, enabled):
    """The pose table to read: the combined solver + network table when it exists (fuse_pose.py),
    otherwise the fitted-template solver table."""
    folder = CALIBRATION.folder if CALIBRATION else "pose_v4" if USE_V4 else "pose_v2"
    combined = data_dir / folder / "results.csv"
    if enabled and not SOLVER_ONLY and combined.exists():
        return combined
    if enabled and template_file(data_dir) is not None:
        return data_dir / "pose_fitted" / "results.csv"


def modified(path):
    return path.stat().st_mtime_ns if path and path.exists() else None


def profile_references(data_dir, poses, rows, reviewed=None):
    """Side views often hide one eye. Recover them without changing final.csv."""
    seen = {(r["file"], r["face"]) for r in rows}
    extra = []
    for (file, face, box), pose in poses.items():
        if (file, face) in seen or not box:
            continue
        if pose.get("conf"):
            # Combined table: the network reads side views the landmarks cannot, so take
            # every strongly turned face it is reasonably sure of.
            if (not 60 <= abs(float(pose["yaw"])) <= 110 or int(pose["conf"]) < 55
                    or float(pose["det_score"]) < .7):
                if not reviewed or (file, face, box) not in reviewed:
                    continue
        elif (not 70 <= abs(float(pose["yaw"])) <= 90 or float(pose["det_score"]) < .7
                or float(pose["rel_error"]) > .15 or pose["ambiguous"] != "False" or int(pose["n_points"]) < 6):
            continue
        stem = Path(file).stem
        if not stem.isdigit() or Path(file).name != file or not (image_directory(data_dir) / file).is_file():
            continue
        extra.append(dict(id=stem, file=file, face=face, bbox=box, points=int(pose["n_points"])))
        seen.add((file, face))
    selection = data_dir / "selection.csv"
    if extra and selection.exists():
        ids = {r["id"] for r in extra}
        with selection.open(encoding="utf8") as fh:
            meta = {r["id"]: r for r in csv.DictReader(fh) if r["id"] in ids}
        for r in extra:
            r.update({k: meta.get(r["id"], {}).get(k, "") for k in ("artist", "characters", "copyrights", "url")})
    return extra


def post_tag_index(data_dir):
    """id -> the people/colour/style tags the browser filters on (danbooru_pipeline.py post-tags)."""
    path = data_dir / "post_tags.csv"
    if not path.exists():
        return {}
    with path.open(encoding="utf8") as fh:
        return {int(r["id"]): r["tags"] for r in csv.DictReader(fh) if r.get("id", "").isdigit()}


def detail_index(data_dir):
    path = data_dir / "face_detail.csv"
    if not path.exists():
        return {}
    with path.open(encoding="utf8") as fh:
        return {(r["file"], r["bbox"]): (int(r["pixels"]), float(r["share"]), float(r["detail"]),
                                         float(r["sharpness"]) if r.get("sharpness") else None)
                for r in csv.DictReader(fh)}


# Faces this soft (Laplacian variance at 256 px, scan_detail.sharpness) are hidden from the
# queues and the browser: upscaled or smeared crops. Below 40 held 58% of the faces skipped
# in Keep / skip and 3 of 41 kept ones. Older face_detail.csv files have no sharpness.
BLUR_FLOOR = 40


def too_blurry(metrics) -> bool:
    return bool(metrics) and len(metrics) > 3 and metrics[3] is not None and metrics[3] < BLUR_FLOOR


def assess_pose(row):
    """Ordinal review priority, not a calibrated probability."""
    if not row or not row.get("yaw"):
        return 0, ["No pose"]
    if row.get("conf"):  # combined table: agreement between solver and network (pose_fusion.py)
        return int(row["conf"]), [r for r in row.get("reasons", "").split("|") if r]
    points = int(row["n_points"])
    error = float(row["rel_error"])
    score = 100 - 350 * error - 9 * (11 - points)
    reasons = []
    if points < 10:
        reasons.append(f"{points} landmarks")
    if error > .09:
        reasons.append("Poor template fit")
    if row["ambiguous"] == "True":
        score -= 35
        reasons.append("Competing poses")
    if row.get("heur_yaw"):
        gap = abs((float(row["yaw"]) - float(row["heur_yaw"]) + 180) % 360 - 180)
        if gap > 15:
            score -= min(30, gap - 10)
            reasons.append(f"Yaw checks differ by {gap:.0f}°")
    if float(row["det_score"]) < .9:
        score -= 15
        reasons.append("Weak face detection")
    return max(0, round(score)), reasons


def quality_predictions(data_dir) -> dict:
    """(file, bbox) -> predicted overall quality 0 (poor) .. 1 (good), from `hq quality`
    (quality_model.py train --write). Empty until that model has been trained."""
    path = data_dir / "quality_pred.csv"
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as fh:
        out = {}
        for r in csv.DictReader(fh):
            try:
                value = float(r.get("overall") or "nan")
            except ValueError:
                continue
            if math.isfinite(value):   # a NaN here would make /api/refs invalid JSON
                out[(r["file"], r["bbox"])] = value
        return out


def assess_detail(metrics):
    if not metrics:
        return "unknown"
    pixels, share, detail = metrics[:3]
    if pixels < 120 or share < 1.5 or detail < 10:
        return "limited"
    if pixels >= 220 and share >= 5 and detail >= 14:
        return "high"
    return "medium"


def hidden_faces(path):
    hidden = set()
    for row in LabelQueue._read_jsonl(path):
        if row["hidden"]:
            hidden.add(row["key"])
        else:
            hidden.discard(row["key"])
    return hidden


def quality_ratings(label_dir) -> dict:
    """Face key -> its latest overall rating in label_dir/quality.jsonl ("clear" undoes one)."""
    latest = {}
    for row in LabelQueue._read_jsonl(Path(label_dir) / "quality.jsonl"):
        key = row["key"]
        if key not in latest or row["saved_ns"] >= latest[key]["saved_ns"]:  # ties: the later line wins
            latest[key] = row
    return {k: r["rating"] for k, r in latest.items() if r["rating"] != "clear"}


def save_quality(label_dir, key, ref, rating, via=None) -> None:
    """Append one overall rating for a face (ref: a RefLibrary face with file and bbox)."""
    record = dict(key=key, rating=rating, saved_ns=time.time_ns(), file=ref["file"],
                  bbox=ref["bbox"], metrics=ref.get("metrics"), detail=ref.get("detail"))
    if via:   # the Keep / skip queue: Keep is Good, Skip is Poor; qp is what the model guessed
        record.update(via=via, predicted=ref.get("qp"))
    path = Path(label_dir) / "quality.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf8") as fh:
        fh.write(json.dumps(record) + "\n")


AXES = ("yaw", "pitch", "roll")


def valid_angles(angles):
    return isinstance(angles, dict) and all(
        type(angles.get(k)) in (int, float) and abs(angles[k]) <= limit
        for k, limit in zip(AXES, (180, 90, 180)))


def head_tilt(yaw: float, pitch: float, roll: float) -> float:
    """How far to turn a picture back so its head sits upright (degrees, clockwise). The same
    rule as tiltDeg in web/browse.js; face_crop(key, tilt) applies it.

    A roll is a turn about the way the face points. Facing the viewer, that is a turn of the
    picture and levelling the eye line undoes it exactly. Facing away to the side, most of it
    leans the head toward or away from the viewer, which no turn of the picture can undo, and
    the short eye line on screen says little. So the answer goes from the eye line's tilt for a
    front view to only the roll's own part in the picture plane for a side view, by how squarely
    the face meets the viewer. Yaw and pitch never count: at roll 0 the answer is 0."""
    R = ep.angles_to_rotation(yaw, pitch, roll)
    facing, r = R[2][2], math.radians(roll)   # facing: 1 toward the viewer, 0 side-on
    alone = math.atan2(2 * math.sin(r) * facing, 2 * math.cos(r) + (1 - math.cos(r)) * (1 - facing ** 2))
    eye = math.atan2(R[1][0], R[0][0])
    more = math.atan2(math.sin(eye - alone), math.cos(eye - alone))
    return math.degrees(alone + max(facing, 0.0) ** 2 * more)


def same_face(a, b):
    if not a or not b or len(a) != 4 or len(b) != 4:
        return False
    def area(box):
        return max(0, box[2]-box[0]) * max(0, box[3]-box[1])
    overlap = area([max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])])
    return overlap > .5 * (area(a) + area(b) - overlap)


class RefLibrary:
    """References for the browser page: data/final.csv rows + images + face thumbnails."""

    THUMB_SIZE = 320
    IMAGE_TYPES = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".webp": "image/webp"}

    def __init__(self, data_dir: Path, fitted=True):
        self.fitted = fitted_path(data_dir, fitted)
        self.data_dir = data_dir
        self.csv_path = data_dir / "final.csv"
        self.original = data_dir / "pose/results.csv"
        self.review_path = LABEL_DIR / "reference_reviews.jsonl"
        self.image_dir = image_directory(data_dir)
        self.thumb_dir = data_dir / "thumbs"
        self._lock = threading.Lock()
        self._mtime = None
        self._refs: list[dict] = []
        self._by_key: dict[str, dict] = {}

    def refs(self) -> list[dict]:
        """Rows of final.csv, reloaded whenever the file changes."""
        if not self.csv_path.exists():
            return []
        mtime = tuple(map(modified, (self.csv_path, self.fitted, self.original, self.data_dir / "face_detail.csv",
                                     self.data_dir / "post_tags.csv", self.data_dir / "layout.csv",
                                     self.data_dir / "quality_pred.csv", self.data_dir / "sources.csv")))
        if USE_V4:
            labels = self.review_path.with_name("labels.jsonl")
            baseline = self.data_dir / "pose_v2/results.csv"
            mtime += (modified(labels), modified(baseline))
        with self._lock:
            if mtime != self._mtime:
                with open(self.csv_path, encoding="utf-8") as fh:
                    rows = list(csv.DictReader(fh))
                poses = fitted_rows(self.fitted)
                original = fitted_rows(self.original)
                details = detail_index(self.data_dir)
                predicted = quality_predictions(self.data_dir)
                sources = source_index(self.data_dir)
                post_tags = post_tag_index(self.data_dir)
                faces = expression_index(self.data_dir)   # Haruka tags -> expression keys
                reviewed = set()
                if USE_V4:
                    # Keep corrected v2 profiles even if v4 confidence falls below the cutoff.
                    edits = {}
                    for label in LabelQueue._read_jsonl(labels):
                        src = label.get("source") or {}
                        if src.get("mode") in ("clear", "uncertain", "hard", "direct") and valid_angles(label.get("label")):
                            edits[src.get("key")] = (src.get("id"), label.get("bbox"))
                    for r in profile_references(self.data_dir, fitted_rows(baseline), rows):
                        key = r["id"] + "_" + r["face"]
                        image_id, box = edits.get(key, (None, None))
                        if image_id == int(r["id"]) and same_face(box, list(map(float, r["bbox"].split()))):
                            reviewed.add((r["file"], r["face"], r["bbox"]))
                rows.extend(profile_references(self.data_dir, poses, rows, reviewed))
                # A face whose box is a pixel off the table's (466 Danbooru faces) is the same face:
                # without this it would keep final.csv's older angles instead of the table's.
                match_rounded_boxes(poses, rows)
                # comic pages, collages, photos (layout.csv; Haruka tags decide where present).
                # tags_haruka.csv is not in the reload check: it grows every second while tagging.
                excluded = excluded_ids(self.data_dir)
                refs, by_key = [], {}
                for r in rows:
                    try:
                        if excluded and int(r["id"]) in excluded:
                            continue
                        identity = (r.get("file"), r.get("face"), r.get("bbox"))
                        fit = poses.get(identity)
                        evidence = fit or original.get(identity)
                        confidence, reasons = assess_pose(evidence)
                        metrics = details.get((identity[0], identity[2]))
                        if too_blurry(metrics):
                            continue
                        if fit:
                            r.update(yaw=fit["yaw"], pitch=fit["pitch"], roll=fit["roll"],
                                     fit_error=fit["rel_error"])
                        ref = {
                            "fitted": bool(fit),
                            "source": (fit or {}).get("source") or "solver",
                            "profile_points": r.get("points"),
                            "confidence": confidence, "reasons": reasons,
                            "points": int(evidence["n_points"]) if evidence else None,
                            "detail": assess_detail(metrics), "metrics": list(metrics) if metrics else None,
                            "qp": predicted.get((identity[0], identity[2])),
                            "origin": sources.get(str(int(r["id"]))) or "danbooru",
                            "key": f"{int(r['id'])}_{int(r.get('face') or 0)}",
                            "id": int(r["id"]),
                            "yaw": float(r["yaw"]),
                            "pitch": float(r["pitch"]),
                            "roll": float(r["roll"]),
                            "fit_error": float(r.get("fit_error") or 0),
                            "artist": r.get("artist", ""),
                            "characters": r.get("characters", ""),
                            "copyrights": r.get("copyrights", ""),
                            "url": r.get("url", ""),
                            # None when the post's tags were never looked up; "" when it has none we keep.
                            "tags": post_tags.get(int(r["id"])),
                            # Expression keys (haruka.EXPRESSIONS); None when Haruka never tagged it.
                            "expr": faces.get(int(r["id"])),
                        }
                    except (KeyError, ValueError):
                        continue
                    bbox = [float(v) for v in (r.get("bbox") or "").split()]
                    if len(bbox) == 4:
                        ref["bbox"] = [round(v) for v in bbox]  # face box, for zooming in the viewer
                    refs.append(ref)
                    by_key[ref["key"]] = {**ref, "file": r.get("file", ""), "bbox": bbox}
                self._refs, self._by_key = refs, by_key
                self._mtime = mtime
            return self._refs

    def set_hidden(self, payload, queue=None):
        self.refs()
        key, hidden = payload.get("key"), payload.get("hidden")
        known = isinstance(key, str) and key in self._by_key
        if not known and queue and isinstance(key, str):
            with queue._lock:
                known = key in queue._load()
        if not known or not isinstance(hidden, bool):
            raise ValueError("Choose a valid reference and visibility.")
        with self._lock:
            self.review_path.parent.mkdir(parents=True, exist_ok=True)
            with self.review_path.open("a", encoding="utf8") as fh:
                fh.write(json.dumps(dict(key=key, hidden=hidden, time=time.time_ns())) + "\n")
        return {"key": key, "hidden": hidden}

    def _image_path(self, image_id: int, file_hint: str = "") -> Path | None:
        if file_hint:
            p = (self.image_dir / file_hint).resolve()
            if self.image_dir.resolve() in p.parents and p.is_file():
                return p
        for p in self.image_dir.glob(f"{image_id}.*"):
            if p.suffix.lower() in self.IMAGE_TYPES:
                return p
        return None

    def image(self, image_id: int) -> tuple[bytes, str] | None:
        self.refs()
        hint = next((r["file"] for r in self._by_key.values() if r["id"] == image_id and r["file"]), "")
        p = self._image_path(image_id, hint)
        return (p.read_bytes(), self.IMAGE_TYPES[p.suffix.lower()]) if p else None

    def thumbnail(self, key: str, tilt: float = 0.0) -> bytes | None:
        """Face crop for the grid. tilt (degrees, clockwise) is how far the head is turned in
        the picture; the crop is turned back by that much, so the face sits upright. Only the
        in-picture rotation changes: yaw and pitch look exactly as drawn."""
        self.refs()
        ref = self._by_key.get(key)
        if ref is None:
            return None
        tilt = round(tilt) if len(ref["bbox"]) == 4 and abs(tilt) >= 3 else 0
        # The file name + box are part of the cache name, so re-running the pipeline
        # (resized images, new face boxes) never shows a stale crop.
        version = hashlib.md5(f"{ref['file']}|{ref['bbox']}".encode()).hexdigest()[:8]
        cached = self.thumb_dir / (f"{key}_{version}_t{tilt}.jpg" if tilt else f"{key}_{version}.jpg")
        if cached.exists():
            return cached.read_bytes()
        crop = self.face_crop(key, tilt)
        if crop is None:
            return None
        ok, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 88])
        if not ok:
            return None
        self.thumb_dir.mkdir(parents=True, exist_ok=True)
        cached.write_bytes(buf.tobytes())
        return buf.tobytes()

    def face_crop(self, key: str, tilt: float = 0.0):
        """The grid crop as pixels (BGR, THUMB_SIZE square), before any encoding: thumbnail()
        saves it as a JPEG, and the public build (deploy/manneko/build.py) as a WebP."""
        self.refs()
        ref = self._by_key.get(key)
        if ref is None:
            return None
        tilt = round(tilt) if len(ref["bbox"]) == 4 and abs(tilt) >= 3 else 0
        p = self._image_path(ref["id"], ref["file"])
        if p is None:
            return None
        img = ep.read_image(p)
        if img is None:
            return None

        h, w = img.shape[:2]
        if len(ref["bbox"]) == 4:
            # Square crop around the face with room for hair, shifted up a little.
            x0, y0, x1, y1 = ref["bbox"]
            size = max(x1 - x0, y1 - y0) * 2.0
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2 - size * 0.08
            if tilt:
                # Cut a wider square about the face (room for the corners), shrink it, then
                # turn it about the face centre and keep the usual framing.
                size, cy = size * 1.5, (y0 + y1) / 2
        else:
            size = min(w, h)
            cx, cy = w / 2, h / 2
        l, t = round(cx - size / 2), round(cy - size / 2)
        r, b = l + round(size), t + round(size)
        pad = max(0, -l, -t, r - w, b - h)
        if pad:
            img = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(24, 24, 28))
            l, t, r, b = l + pad, t + pad, r + pad, b + pad
        if tilt:
            wide = round(self.THUMB_SIZE * 1.5)
            crop = cv2.resize(img[t:b, l:r], (wide, wide), interpolation=cv2.INTER_AREA)
            turn = cv2.getRotationMatrix2D((wide / 2, wide / 2), tilt, 1.0)   # counter-clockwise undoes the tilt
            turn[0, 2] += self.THUMB_SIZE / 2 - wide / 2
            turn[1, 2] += self.THUMB_SIZE * 0.58 - wide / 2                   # face a little below centre: room for hair
            crop = cv2.warpAffine(crop, turn, (self.THUMB_SIZE, self.THUMB_SIZE), flags=cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_CONSTANT, borderValue=(24, 24, 28))
        else:
            crop = cv2.resize(img[t:b, l:r], (self.THUMB_SIZE, self.THUMB_SIZE), interpolation=cv2.INTER_AREA)
        return crop


def balanced_review(ordered):
    """Interleave difficult angle groups, preferring different artists within each."""
    counts, artists = Counter(), Counter()
    ranked = []
    for i, r in enumerate(ordered):
        if abs(r["pitch"]) >= 25:
            group = "up" if r["pitch"] > 0 else "down"
        elif abs(r["roll"]) >= 35:
            group = "roll"
        elif abs(r["yaw"]) >= 60:
            group = "profile"
        else:
            group = "other"
        artist = r.get("artist") or r["id"]
        ranked.append((artists[group, artist], i, group, r))
        artists[group, artist] += 1
    result = []
    for _, i, group, r in sorted(ranked):
        result.append((counts[group], i, r))
        counts[group] += 1
    return [r for _, _, r in sorted(result)]


class LabelQueue:
    """Dataset faces to label next, for the review page's queues (train_page.py).

    "hard":   faces the estimate is most likely wrong about (ambiguous, bad fit, PnP and the
              2D check disagree, no pose) or that sit at rarely covered angles, spread
              across artists so every art style gets labels.
    "random": a fixed shuffled order, for an unbiased test set to measure accuracy on.
    """

    MODES = ("hard", "random", "uncertain", "clear", "repeat")
    MIN_FACE_SCORE = 0.7
    ARTIST_PENALTY = 0.4  # each face already picked from an artist lowers the next one's score

    def __init__(self, data_dir: Path, label_dir: Path, fitted=True):
        self.fitted = fitted_path(data_dir, fitted)
        self.library = RefLibrary(data_dir, fitted)
        self.library.review_path = label_dir / "reference_reviews.jsonl"
        self.results_path = data_dir / "pose" / "results.csv"
        self.selection_path = data_dir / "selection.csv"
        self.layout_path = data_dir / "layout.csv"
        self.image_dir = image_directory(data_dir)
        self.labels_path = label_dir / "labels.jsonl"
        self.skips_path = label_dir / "skipped.jsonl"
        self._lock = threading.Lock()
        self._mtime = None
        self._faces: dict[str, dict] = {}
        self._random_order: list[str] = []
        # Libraries whose evaluation faces the blind repeat queue draws from (--repeat-also adds more).
        self.repeat_libraries = [repeats.Library(label_dir.name, data_dir, label_dir)]

    def _load(self) -> dict[str, dict]:
        """All measured dataset faces with a priority score, reloaded when results.csv changes."""
        if not self.results_path.exists():
            return {}
        detail_path = self.layout_path.with_name("face_detail.csv")
        mtime = modified(self.results_path), modified(self.fitted), modified(self.layout_path), modified(detail_path)
        if mtime == self._mtime:
            return self._faces

        meta = {}
        if self.selection_path.exists():
            with open(self.selection_path, encoding="utf-8") as fh:
                meta = {r["id"]: r for r in csv.DictReader(fh)}
        present = {p.name for p in self.image_dir.iterdir()} if self.image_dir.exists() else set()
        with open(self.results_path, encoding="utf-8") as fh:
            latest = {(r["image"].replace("\\", "/"), r["face"]): r for r in csv.DictReader(fh)}

        def num(v):
            return float(v) if v not in ("", None) else None

        poses = fitted_rows(self.fitted)
        excluded = excluded_ids(self.layout_path.parent)   # comic pages and collages (layout.csv)
        details = detail_index(self.layout_path.parent)
        faces, left_out = {}, []
        for r in latest.values():
            file = r["image"].replace("\\", "/")
            stem = Path(file).stem
            if not stem.isdigit() or Path(file).name not in present:
                continue
            if (num(r["det_score"]) or 0) < self.MIN_FACE_SCORE:
                continue
            if int(stem) in excluded or too_blurry(details.get((Path(file).name, r["bbox"]))):
                # kept out of the queue only; the shuffle below still counts it, so the
                # random order of the other faces does not move when an image is excluded
                left_out.append(f"{int(stem)}_{int(r['face'])}")
                continue
            r = poses.get((file, r["face"], r["bbox"]), r)
            m = meta.get(stem, {})
            f = {
                "key": f"{int(stem)}_{int(r['face'])}", "id": int(stem), "face": int(r["face"]), "file": file,
                "bbox": [float(v) for v in (r.get("bbox") or "").split()],
                "yaw": num(r["yaw"]), "pitch": num(r["pitch"]), "roll": num(r["roll"]),
                "rel_error": num(r["rel_error"]), "ambiguous": r["ambiguous"] == "True",
                "heur_yaw": num(r["heur_yaw"]),
                "artist": m.get("artist", ""), "characters": m.get("characters", ""),
                "copyrights": m.get("copyrights", ""),
            }
            faces[f["key"]] = f

        # Rarity of each angle cell (15 deg; yaw folded, since mirrored references cover both sides).
        def cell(f):
            return min(5, int(abs(f["yaw"]) // 15)), max(-4, min(3, math.floor(f["pitch"] / 15)))
        counts = Counter(cell(f) for f in faces.values() if f["yaw"] is not None)
        peak = max(counts.values(), default=1)

        for f in faces.values():
            score, reasons = 0.0, []
            if f["yaw"] is None:
                score += 1.2
                reasons.append("no pose")
            else:
                if f["ambiguous"]:
                    score += 1.0
                    reasons.append("ambiguous")
                if f["rel_error"] is not None and f["rel_error"] > 0.08:
                    score += min(1.0, (f["rel_error"] - 0.08) / 0.12)
                    if f["rel_error"] > 0.12:
                        reasons.append(f"fit error {f['rel_error']:.2f}")
                if f["heur_yaw"] is not None:
                    gap = abs(f["yaw"] - f["heur_yaw"])
                    if gap > 12:
                        score += 0.8 * min(1.0, gap / 40)
                        reasons.append(f"2D check off by {gap:.0f}°")
                rarity = math.log(peak / counts[cell(f)]) / math.log(peak) if peak > 1 else 0.0
                score += rarity
                if rarity > 0.5:
                    reasons.append("rare angle")
            f["score"], f["reasons"] = round(score, 3), reasons

        keys = sorted([*faces, *left_out])
        random.Random(0).shuffle(keys)
        keys = [k for k in keys if k in faces]
        self._faces, self._random_order, self._mtime = faces, keys, mtime
        return faces

    @staticmethod
    def _read_jsonl(path: Path) -> list[dict]:
        if not path.exists():
            return []
        out = []
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                try:
                    out.append(json.loads(line))
                except ValueError:
                    continue
        return out

    def quality_ratings(self):
        return quality_ratings(self.labels_path.parent)

    def rate_quality(self, payload):
        key, rating, via = payload.get("key"), payload.get("rating"), payload.get("via")
        if not isinstance(key, str) or rating not in ("good", "acceptable", "poor", "clear"):
            raise ValueError("Choose a face and a valid quality rating.")
        if via not in (None, "keep"):
            raise ValueError("Unknown rating source.")
        self.library.refs()
        with self._lock:
            ref = self.library._by_key.get(key) or self._load().get(key)
            if not ref or not ref["bbox"]:
                raise ValueError("This face is no longer in the collection.")
            save_quality(self.labels_path.parent, key, ref, rating, via)
        return {"key": key, "rating": rating}

    # Per-aspect reference scores (labels/aspects.jsonl), separate from the overall rating
    # above. They capture how an art style affects a reference, for quality_model.py.
    ASPECTS = ("construction", "proportions")

    def aspect_ratings(self):
        latest = {}
        for row in self._read_jsonl(self.labels_path.with_name("aspects.jsonl")):
            slot = (row.get("key"), row.get("aspect"))
            if slot not in latest or row["saved_ns"] > latest[slot]["saved_ns"]:
                latest[slot] = row
        out = {}
        for (key, aspect), row in latest.items():
            if row["score"] != "clear" and aspect in self.ASPECTS:
                out.setdefault(key, {})[aspect] = row["score"]
        return out

    def rate_aspect(self, payload):
        key, aspect, score = payload.get("key"), payload.get("aspect"), payload.get("score")
        if not isinstance(key, str) or aspect not in self.ASPECTS or score not in ("good", "fair", "poor", "clear"):
            raise ValueError("Choose a face, an aspect and a valid score.")
        self.library.refs()
        with self._lock:
            ref = self.library._by_key.get(key) or self._load().get(key)
            if not ref or not ref["bbox"]:
                raise ValueError("This face is no longer in the collection.")
            record = dict(key=key, aspect=aspect, score=score, saved_ns=time.time_ns(), file=ref["file"],
                          bbox=ref["bbox"], metrics=ref.get("metrics"), detail=ref.get("detail"))
            path = self.labels_path.with_name("aspects.jsonl")
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf8") as fh:
                fh.write(json.dumps(record) + "\n")
        return {"key": key, "aspect": aspect, "score": score}

    def feedback(self):
        """Latest verified edits, separate from the random evaluation cohort."""
        self.library.refs()
        edits, reserved, confidence = {}, set(), {}
        for row in self._read_jsonl(self.labels_path):
            source = row.get("source") or {}
            key = source.get("key")
            if source.get("mode") == "random":
                reserved.add(key)
                continue
            ref = self.library._by_key.get(key)
            if (ref and source.get("mode") in ("clear", "uncertain", "hard", "direct")
                    and ref["id"] == source.get("id") and valid_angles(row.get("label"))
                    and same_face(row.get("bbox"), ref["bbox"])):
                edits[key] = {k: row["label"][k] for k in AXES}
                confidence[key] = row.get("human_confidence")
        return {"quality": self.quality_ratings(), "hidden": sorted(hidden_faces(self.library.review_path)),
                "human_confidence": {k: v for k, v in confidence.items() if v and k not in reserved},
                "edits": {k: v for k, v in edits.items() if k not in reserved},
                "reserved": sorted(k for k in reserved if k)}

    def direct(self, key):
        feedback = self.feedback()
        ref = self.library._by_key.get(key)
        if not ref or key in feedback["reserved"]:
            return None
        return dict(ref, face=int(key.split("_")[1]), mode="direct", quality=feedback["quality"].get(key),
                    correction=feedback["edits"].get(key), human_confidence=feedback["human_confidence"].get(key),
                    reasons=["Original orientation", *ref["reasons"]])

    def validate_review(self, payload):
        source = payload.get("source") or {}
        if source.get("mode") not in ("clear", "uncertain", "direct", "hard"):
            return
        key = source.get("key")
        self.library.refs()
        ref = self.library._by_key.get(key)
        if not ref and source["mode"] == "hard":
            return  # hard queue also includes faces outside the browser
        if (not ref or ref["id"] != source.get("id") or key in self.feedback()["reserved"]
                or not same_face(payload.get("bbox"), ref["bbox"])):
            raise ValueError("Face does not match this reference or is reserved for testing.")
        path = self.library._image_path(ref["id"], ref["file"])
        data = path.read_bytes() if path else None
        if not data or hashlib.sha1(data).hexdigest() != payload.get("sha1"):
            raise ValueError("Reference changed. Reopen it before saving.")
        source["baseline"] = {k: ref[k] for k in AXES}
        source["confidence"] = ref["confidence"]
        source["detail"] = ref["detail"]
        return data, path.name  # a browser review can survive a server restart

    def _done(self) -> tuple[dict[str, str], set[str]]:
        """Queue faces already labeled ({key: mode}) and skipped."""
        labeled = {}
        for r in self._read_jsonl(self.labels_path):
            src = r.get("source") or {}
            if src.get("key"):
                labeled[src["key"]] = src.get("mode", "")
        skipped = {(r.get("source") or {}).get("key") for r in self._read_jsonl(self.skips_path)}
        return labeled, skipped - {None}

    def _repeat_library(self, name):
        for lib in self.repeat_libraries:
            if lib.name == name:
                return lib
        raise ValueError("Unknown repeat library.")

    def next(self, mode: str, n: int) -> dict:
        if mode not in self.MODES:
            raise ValueError(f"Unknown queue mode {mode!r}.")
        if mode == "repeat":
            # Progress only: the training page lists the faces (train_page.py), blind.
            with self._lock:
                stats = repeats.plan(self.repeat_libraries)[1]
            return {"items": [], "stats": {"repeat": stats, "total": stats["target"]}}
        with self._lock:
            faces = self._load()
            labeled, skipped = self._done()
            done = labeled.keys() | skipped | hidden_faces(self.library.review_path)
            review_count = None
            if mode in ("uncertain", "clear"):
                eligible = [r for r in self.library.refs() if r["confidence"] < 60
                            and r["key"] in faces and r["key"] not in done
                            and (mode != "clear" or r["detail"] in ("medium", "high"))]
                if USE_V4 and mode == "clear":
                    ratings = self.quality_ratings()
                    eligible = [r for r in eligible if ratings.get(r["key"]) != "poor"
                                and same_face(r["bbox"], faces[r["key"]]["bbox"])]
                review_count = len(eligible)
                picks = []
                ordered = sorted(eligible, key=lambda r: (r["confidence"], r["key"]))
                if USE_V4 and mode == "clear":
                    ordered = balanced_review(ordered)
                for r in ordered[:n]:
                    reasons = ["Low pose confidence", *r["reasons"], r["detail"] + " detail"]
                    picks.append(dict(faces[r["key"]], reasons=reasons))
            elif mode == "random":
                picks = [faces[k] for k in self._random_order if k not in done][:n]
            else:
                picks = self._hardest(faces, labeled, done, n)
            remaining = sum(1 for k in faces if k not in done)

        ratings = self.quality_ratings() if picks else {}
        modes = Counter(labeled.values())
        fields = ("key", "id", "face", "file", "bbox", "yaw", "pitch", "roll", "rel_error", "ambiguous",
                  "artist", "characters", "copyrights", "score", "reasons")
        return {
            "items": [{**{k: f[k] for k in fields}, "mode": mode, "quality": ratings.get(f["key"])} for f in picks],
            "stats": {"review_count": review_count, "reviewed": modes["uncertain"] + modes["clear"], "hard": modes["hard"], "random": modes["random"], "skipped": len(skipped),
                      "remaining": remaining, "total": len(faces)},
        }

    def _hardest(self, faces: dict, labeled: dict, done, n: int) -> list[dict]:
        """Highest score first, with a penalty per face already taken from the same artist."""
        import heapq

        def artist(f):
            return f["artist"] or f"post:{f['id']}"  # unknown artist: every post counts as its own
        per_artist = Counter(artist(faces[k]) for k in labeled if k in faces)
        heap = [(-f["score"], f["key"]) for k, f in faces.items() if k not in done]
        heapq.heapify(heap)
        picks = []
        while heap and len(picks) < n:
            neg, key = heapq.heappop(heap)
            f = faces[key]
            effective = f["score"] - self.ARTIST_PENALTY * per_artist[artist(f)]
            if effective < -neg - 1e-9:
                heapq.heappush(heap, (-effective, key))  # stale: re-queue at its current score
                continue
            picks.append(f)
            per_artist[artist(f)] += 1
        return picks

    def skip(self, payload: dict) -> int:
        src = payload.get("source") or {}
        if not src.get("key"):
            raise ValueError("Missing source key.")
        record = {"source": src, "note": str(payload.get("note", ""))}
        with self._lock:
            self.skips_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.skips_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            return len(self._done()[1])


def make_handler(service: PoseService, library: RefLibrary, queue: LabelQueue):
    train = TrainPage(service, queue)

    class Handler(BaseHTTPRequestHandler):
        def log_request(self, code="-", size="-"):
            if str(getattr(code, "value", code)).startswith(("4", "5")):
                super().log_request(code, size)

        def _send(self, status: int, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_picture(self, body: bytes, content_type: str) -> None:
            """A thumbnail or image. The browser may keep it but must check back each time
            (no-cache), so a crop remade by the pipeline shows at once; an unchanged one costs
            an empty 304 instead of the whole file again on every redraw of the grid."""
            etag = f'"{hashlib.md5(body).hexdigest()}"'
            unchanged = self.headers.get("If-None-Match") == etag
            self.send_response(HTTPStatus.NOT_MODIFIED if unchanged else HTTPStatus.OK)
            self.send_header("ETag", etag)
            self.send_header("Cache-Control", "no-cache")
            if not unchanged:
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if not unchanged:
                self.wfile.write(body)

        def _json(self, status: int, obj) -> None:
            self._send(status, json.dumps(obj).encode("utf-8"), "application/json")

        def _read_body(self) -> bytes:
            length = int(self.headers.get("Content-Length") or 0)
            if length <= 0:
                raise ValueError("Empty request body.")
            if length > MAX_UPLOAD_BYTES:
                raise ValueError("File too large (40 MB max).")
            return self.rfile.read(length)

        def do_GET(self):
            route = self.path.split("?", 1)[0]
            try:
                if route == "/api/refs":
                    refs = library.refs()
                    self._json(HTTPStatus.OK, {"source": str(library.csv_path), "refs": refs, "hidden": sorted(hidden_faces(library.review_path))})
                    return
                if route == "/api/feedback":
                    self._json(HTTPStatus.OK, queue.feedback())
                    return
                if route == "/api/aspects":
                    self._json(HTTPStatus.OK, queue.aspect_ratings())
                    return
                if m := re.fullmatch(r"/api/review/(\d+_\d+)", route):
                    item = queue.direct(m.group(1))
                    self._json(HTTPStatus.OK if item else HTTPStatus.NOT_FOUND,
                               item or {"error": "Reference missing or reserved for testing."})
                    return
                if route == "/api/queue":
                    params = parse_qs(self.path.partition("?")[2])
                    mode = params.get("mode", ["hard"])[0]
                    n = max(0, min(100, int(params.get("n", ["20"])[0])))
                    self._json(HTTPStatus.OK, queue.next(mode, n))
                    return
                if m := re.fullmatch(r"/thumb/(\d+_\d+)\.jpg", route):
                    turn = re.search(r"[?&]tilt=(-?\d{1,3})(?:&|$)", self.path)
                    data = library.thumbnail(m.group(1), max(-180, min(180, int(turn.group(1)))) if turn else 0)
                    if data is None:
                        self._send(HTTPStatus.NOT_FOUND, b"Not found", "text/plain")
                    else:
                        self._send_picture(data, "image/jpeg")
                    return
                # The training page (web/train.html), asking this PC instead of the site's Worker.
                if route == "/api/pack":
                    try:
                        self._json(HTTPStatus.OK, train.pack(parse_qs(self.path.partition("?")[2])))
                    except ValueError as e:
                        self._json(HTTPStatus.NOT_FOUND, {"error": str(e)})
                    return
                if m := re.fullmatch(r"/img/((?:repeat/)?[\w.-]+/\d+_\d+\.jpg)", route):
                    data = train.image(m.group(1))
                    if data is None:
                        self._send(HTTPStatus.NOT_FOUND, b"Not found", "text/plain")
                    else:
                        self._send_picture(data, "image/jpeg")
                    return
                if m := re.fullmatch(r"/image/(\d+)", route):
                    found = library.image(int(m.group(1)))
                    if found is None:
                        self._send(HTTPStatus.NOT_FOUND, b"Not found", "text/plain")
                    else:
                        self._send_picture(*found)
                    return
            except Exception as e:
                self.log_error("Error handling %s: %r", self.path, e)
                self._json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"{type(e).__name__}: {e}"})
                return

            rel = unquote(route).lstrip("/") or "index.html"
            path = (WEB_DIR / rel).resolve()
            if WEB_DIR not in path.parents or not path.is_file():
                self._send(HTTPStatus.NOT_FOUND, b"Not found", "text/plain")
                return
            ctype = CONTENT_TYPES.get(path.suffix.lower(), "application/octet-stream")
            self._send(HTTPStatus.OK, path.read_bytes(), ctype)

        def do_POST(self):
            try:
                if self.path == "/api/estimate":
                    filename = unquote(self.headers.get("X-Filename") or "upload.png")
                    filename = re.sub(r"[\\/:*?\"<>|]", "_", filename)[:200]
                    self._json(HTTPStatus.OK, service.analyze(self._read_body(), filename))
                elif self.path == "/api/save":
                    self._json(HTTPStatus.OK, train.save(json.loads(self._read_body())))
                elif self.path == "/api/quality":
                    self._json(HTTPStatus.OK, queue.rate_quality(json.loads(self._read_body())))
                elif self.path == "/api/aspects":
                    self._json(HTTPStatus.OK, queue.rate_aspect(json.loads(self._read_body())))
                elif self.path == "/api/visibility":
                    self._json(HTTPStatus.OK, library.set_hidden(json.loads(self._read_body()), queue))
                elif self.path == "/api/label":
                    payload = json.loads(self._read_body())
                    verified_image = queue.validate_review(payload)
                    count = service.save_label(payload, verified_image)
                    self._json(HTTPStatus.OK, {"count": count})
                else:
                    self._json(HTTPStatus.NOT_FOUND, {"error": "Unknown endpoint"})
            except ValueError as e:
                self._json(HTTPStatus.BAD_REQUEST, {"error": str(e)})
            except Exception as e:  # keep the server alive, surface the error in the page
                self.log_error("Error handling %s: %r", self.path, e)
                self._json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"{type(e).__name__}: {e}"})

    return Handler


NET_NAME = "pose_net"


def load_network(device: str):
    """(model, device) for the pose network, or None when it is not installed here.

    The checker works without it: estimates then come from the landmark solver alone.
    """
    name = NET_NAME
    if USE_V4:
        from manneko.pose.pose_v4 import CHECKPOINT
        name = CHECKPOINT
    path = ROOT / "models" / "pose_net" / (name + ".pt")
    if not path.exists():
        print(f"Pose network not found ({path}); live estimates use the landmark solver alone.", flush=True)
        return None
    try:
        from manneko.pose import pose_net
        print(f"Loading pose network on {device} ...", flush=True)
        return pose_net.load_model(name, device), device
    except Exception as err:  # missing timm, unreadable checkpoint: keep the checker usable
        print(f"Pose network unavailable ({err}); live estimates use the landmark solver alone.", flush=True)
        return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adaptive", action="store_true", help="allow compact facial proportions")
    ap.add_argument("--robust", action="store_true", help="reduce influence of inconsistent landmarks")
    ap.add_argument("--weighted", action="store_true", help="refine live poses with landmark confidence")
    ap.add_argument("--port", type=int, default=8000)
    preview = ap.add_mutually_exclusive_group()
    preview.add_argument("--v4", action="store_true", help="use the separate v4 library and live estimator")
    preview.add_argument("--calibrated", nargs="?", const="shared", choices=yaw_calibration.PROFILES,
                         help="preview the matching calibrated table and model")
    ap.add_argument("--solver-only", action="store_true",
                    help="browser angles from the landmark solver alone (ignore data/pose_v2)")
    ap.add_argument("--no-network", action="store_true",
                    help="live estimates from the landmark solver alone (skip models/pose_net)")
    choice = ap.add_mutually_exclusive_group()
    choice.add_argument("--original", action="store_true", help="use the original template and CSV angles")
    choice.add_argument("--template", type=Path, help="JSON file overriding the 3D template points")
    ap.add_argument("--detector", default="yolov3", choices=["yolov3", "faster-rcnn"])
    ap.add_argument("--device", default=None, help="cpu or cuda:0 (default: auto)")
    ap.add_argument("--min-score", type=float, default=0.3)
    ap.add_argument("--min-face-score", type=float, default=0.5)
    ap.add_argument("--focal-scale", type=float, default=3.0)
    ap.add_argument("--data", type=Path, default=ROOT / "data",
                    help="folder with final.csv and images/ for the reference browser")
    ap.add_argument("--labels", type=Path, default=ROOT / "labels",
                    help="folder for labels.jsonl, images/ and reference_reviews.jsonl")
    ap.add_argument("--net", default="pose_net",
                    help="checkpoint name under models/pose_net (falls back to pose_net if missing)")
    ap.add_argument("--no-detector", action="store_true",
                    help="skip loading the detector (reference browser only; starts instantly)")
    ap.add_argument("--no-browser", action="store_true", help="don't open the page automatically")
    ap.add_argument("--repeat-also", action="append", default=[], metavar="DATA=LABELS",
                    help="another library whose evaluation faces join the training page's blind repeat queue (repeatable), "
                         "e.g. data=labels")
    ap.add_argument("--turns", action="store_true",
                    help="also find upside-down and sideways faces (detect at 0/90/180/270 degrees)")
    args = ap.parse_args()

    sys.stdout.reconfigure(errors="replace")
    global SOLVER_ONLY, USE_V4, CALIBRATION, LABEL_DIR, NET_NAME
    SOLVER_ONLY = args.solver_only
    LABEL_DIR = args.labels
    NET_NAME = args.net
    CALIBRATION = yaw_calibration.PROFILES.get(args.calibrated)
    if CALIBRATION:
        if SOLVER_ONLY or args.original or args.template or args.net != "pose_net":
            ap.error("--calibrated selects its own model and requires the fitted template and combined poses")
        if not (args.data / CALIBRATION.folder / "results.csv").is_file():
            ap.error(f"Run python -m manneko.pose.fuse_pose --calibrated {args.calibrated} for this library first")
        if not args.no_detector and not args.no_network:
            NET_NAME = CALIBRATION.checkpoint
            if not (ROOT / "models/pose_net" / (NET_NAME + ".pt")).is_file():
                ap.error("Run python -m manneko.pipeline.hq calibrate first")
    if NET_NAME != "pose_net" and not (ROOT / "models" / "pose_net" / (NET_NAME + ".pt")).exists():
        print(f"models/pose_net/{NET_NAME}.pt not found; using pose_net.", flush=True)
        NET_NAME = "pose_net"
    USE_V4 = args.v4
    if USE_V4 and (SOLVER_ONLY or args.original or args.template):
        ap.error("--v4 requires the fitted template and combined poses")
    if USE_V4 and not (args.data / "pose_v4/results.csv").is_file():
        ap.error("Run python -m manneko.pose.pose_v4 before starting --v4")

    template = dict(ep.DEFAULT_TEMPLATE)
    fitted = not args.original and args.template is None
    path = template_file(args.data) if fitted else args.template
    if path and (args.template or path.exists()):
        template.update({k: tuple(v) for k, v in json.loads(path.read_text()).items()})
        print(f"Pose template: {path}", flush=True)

    detector = network = None
    if not args.no_detector:
        # Use the bundled detector weights without the launchers' environment variables,
        # so plain "python -m manneko.app" works the same as the .bat files.
        if (ROOT / "hf_cache" / "hub").is_dir():
            os.environ.setdefault("HF_HUB_CACHE", str(ROOT / "hf_cache" / "hub"))
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
        import torch
        from anime_face_detector import create_detector

        device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        print(f"Loading detector on {device} ...", flush=True)
        detector = create_detector(args.detector, device=device)
        network = load_network(device) if not (args.no_network or args.solver_only) else None

    fusion_sources = source_index(args.data) if network and CALIBRATION and CALIBRATION.adaptive_fusion else None
    service = PoseService(detector, template, args.min_score, args.min_face_score, args.focal_scale,
                          weighted=args.weighted, robust=args.robust, adaptive=args.adaptive, network=network,
                          turns=args.turns, fusion_sources=fusion_sources)
    library = RefLibrary(args.data.resolve(), fitted)
    queue = LabelQueue(args.data.resolve(), LABEL_DIR, fitted)
    queue.library = library
    for pair in args.repeat_also:
        data, _, labels = pair.partition("=")
        if not labels or not Path(labels).is_dir():
            ap.error(f"--repeat-also expects DATA=LABELS with an existing labels folder, got {pair!r}")
        name = Path(labels).resolve().name
        if any(lib.name == name for lib in queue.repeat_libraries):
            ap.error(f"--repeat-also: two label folders are both named {name!r}")
        queue.repeat_libraries.append(repeats.Library(name, Path(data).resolve(), Path(labels).resolve()))
    # On Windows, SO_REUSEADDR lets several servers bind the same port and an old one keeps
    # answering requests, so turn it off there and fail loudly instead.
    ThreadingHTTPServer.allow_reuse_address = sys.platform != "win32"
    try:
        server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(service, library, queue))
    except OSError:
        sys.exit(f"Port {args.port} is already in use. Stop the other app.py (Ctrl+C in its terminal), "
                 f"or pick another port with --port {args.port + 1}.")
    url = f"http://127.0.0.1:{args.port}/"
    print(f"Pose checker:       {url}", flush=True)
    print(f"Reference browser:  {url}browse.html  ({len(library.refs())} references in {library.csv_path})",
          flush=True)
    print("Ctrl+C to stop", flush=True)
    if args.no_detector or USE_V4:
        url += "browse.html"
    if not args.no_browser:
        threading.Timer(0.5, webbrowser.open, (url,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()

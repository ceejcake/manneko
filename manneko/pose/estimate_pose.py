"""Estimate anime head pose (yaw / pitch / roll) from anime-face-detector landmarks.

Pipeline: detect faces + 28 landmarks -> build semantic points (eye corners, brows,
nose, mouth, chin) -> solvePnP against a 3D anime head template -> Euler angles.

Angle convention (degrees, relative to the camera):
    yaw   > 0 : face turned toward the viewer's right (image right)
    pitch > 0 : looking up
    roll  > 0 : head tilted clockwise on screen

Usage:
    python -m manneko.pose.estimate_pose path/to/image_or_folder [-o results] [--show-indices] [--turns]

--turns also detects in the picture turned by 90/180/270 degrees, so upside-down and sideways
heads are solved where they look upright; angles and boxes are reported in the original picture.
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import math
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
RESULT_FIELDS = ["image", "face", "det_score", "bbox", "n_points", "yaw", "pitch", "roll",
                 "rel_error", "ambiguous", "heur_yaw", "heur_roll", "overlay"]

# Landmark groups of anime-face-detector (derived from its flip pairs).
# Left/right inside each pair is decided at runtime by image x-position,
# so we never depend on which index is "left".
CONTOUR = [0, 1, 2, 3, 4]          # 2 = chin (unpaired center)
BROWS = ([5, 6, 7], [8, 9, 10])
EYES = ([11, 12, 13, 14, 15, 16], [17, 18, 19, 20, 21, 22])
NOSE = 23
MOUTH_CORNERS = (24, 26)
MOUTH_CENTER = (25, 27)            # top/bottom lip centers, averaged
CHIN = 2

# 3D head template in head coordinates (OpenCV style):
#   x = image right when frontal, y = down, z = away from the viewer.
# Units: distance between eye centers ~= 1. "_l" = image-left when frontal.
# These are ROUGH guesses; measure a VRoid head in Blender and pass --template.
DEFAULT_TEMPLATE = {
    "eye_l_outer": (-0.80, 0.00, 0.30),
    "eye_l_inner": (-0.22, 0.02, 0.08),
    "eye_r_inner": (0.22, 0.02, 0.08),
    "eye_r_outer": (0.80, 0.00, 0.30),
    "brow_l": (-0.50, -0.50, 0.12),
    "brow_r": (0.50, -0.50, 0.12),
    "nose": (0.00, 0.55, -0.25),
    "mouth_l": (-0.28, 1.00, 0.12),
    "mouth_r": (0.28, 1.00, 0.12),
    "mouth_c": (0.00, 1.00, 0.02),
    "chin": (0.00, 1.45, 0.15),
}


# ---------------------------------------------------------------------------
# Image IO (cv2.imread/imwrite fail on non-ASCII Windows paths)
# ---------------------------------------------------------------------------

def read_image(path: Path) -> np.ndarray | None:
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None


def write_image(path: Path, img: np.ndarray) -> None:
    ok, buf = cv2.imencode(path.suffix, img)
    if ok:
        buf.tofile(str(path))


# ---------------------------------------------------------------------------
# Landmarks -> semantic 2D points
# ---------------------------------------------------------------------------

def semantic_points(kps: np.ndarray, min_score: float) -> dict[str, tuple[np.ndarray, float]]:
    """Map the 28 raw keypoints to named points with a confidence each."""
    xy, sc = kps[:, :2], kps[:, 2]
    pts: dict[str, tuple[np.ndarray, float]] = {}

    def add(name, p, s):
        if s >= min_score:
            pts[name] = (np.asarray(p, dtype=np.float64), float(s))

    # Eyes: sort the two groups by centroid x, then take corners along the eye axis.
    eyes = sorted(EYES, key=lambda g: xy[g, 0].mean())
    c_l, c_r = xy[eyes[0]].mean(0), xy[eyes[1]].mean(0)
    axis = c_r - c_l
    if np.linalg.norm(axis) > 1e-6:
        axis = axis / np.linalg.norm(axis)
        for side, group, center in (("l", eyes[0], c_l), ("r", eyes[1], c_r)):
            proj = (xy[group] - center) @ axis
            lo, hi = group[int(np.argmin(proj))], group[int(np.argmax(proj))]
            outer, inner = (lo, hi) if side == "l" else (hi, lo)
            s = sc[group].min()
            add(f"eye_{side}_outer", xy[outer], s)
            add(f"eye_{side}_inner", xy[inner], s)

    brows = sorted(BROWS, key=lambda g: xy[g, 0].mean())
    add("brow_l", xy[brows[0]].mean(0), sc[brows[0]].min())
    add("brow_r", xy[brows[1]].mean(0), sc[brows[1]].min())

    add("nose", xy[NOSE], sc[NOSE])

    ml, mr = sorted(MOUTH_CORNERS, key=lambda i: xy[i, 0])
    add("mouth_l", xy[ml], sc[ml])
    add("mouth_r", xy[mr], sc[mr])
    mc = list(MOUTH_CENTER)
    add("mouth_c", xy[mc].mean(0), sc[mc].min())

    add("chin", xy[CHIN], sc[CHIN])
    return pts


# ---------------------------------------------------------------------------
# Pose solving
# ---------------------------------------------------------------------------

def rotation_to_angles(rot: np.ndarray) -> tuple[float, float, float]:
    """Head->camera rotation matrix to (yaw, pitch, roll) in our convention."""
    a, b, c = Rotation.from_matrix(rot).as_euler("YXZ", degrees=True)
    # Raw +a turns the nose toward image-left, raw +b tips it down (y is down).
    return -a, -b, c


def angles_to_rotation(yaw: float, pitch: float, roll: float) -> np.ndarray:
    return Rotation.from_euler("YXZ", [-yaw, -pitch, roll], degrees=True).as_matrix()


def camera_matrix(w: int, h: int, focal_scale: float) -> np.ndarray:
    f = focal_scale * max(w, h)
    return np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]], dtype=np.float64)


def refine_weighted(obj, img, K, rvec, tvec, weights):
    """Refine an OpenCV seed using confidence times squared pixel error."""
    root = np.sqrt(weights).repeat(2)

    def residual(x):
        uv, _ = cv2.projectPoints(obj, x[:3], x[3:], K, None)
        return (uv[:, 0] - img).ravel() * root

    def jacobian(x):
        _, jac = cv2.projectPoints(obj, x[:3], x[3:], K, None)
        return jac[:, :6] * root[:, None]

    seed = np.r_[rvec.ravel(), tvec.ravel()]
    try:
        fit = least_squares(residual, seed, jac=jacobian, method="lm", max_nfev=20)
        x = fit.x
        if np.isfinite(x).all() and np.isfinite(fit.cost) and fit.cost <= 0.5 * np.sum(residual(seed)**2):
            depth = obj @ cv2.Rodrigues(x[:3])[0][2] + x[5]
            if np.all(depth > 0):
                return x[:3, None], x[3:, None]
    except (cv2.error, ValueError, np.linalg.LinAlgError):
        pass
    return rvec, tvec


def scaled_template(template, height):
    """Scale vertical feature spacing around the eye line, preserving depth and width."""
    return {name: (x, .01 + (y - .01) * height, z) for name, (x, y, z) in template.items()}


def adapt_height(pose, names, obj, img, K, scale_px):
    # Require evidence from both eyes and the lower face. Side views provide
    # little information about height vs foreshortening.
    if (abs(pose["yaw"]) > 55 or len(names) < 9 or "chin" not in names or "nose" not in names
            or sum(n.startswith("eye_") for n in names) != 4):
        return
    weights = np.array([pose["weights"][n] for n in names])
    # Mouth corners and lip centre move together. Avoid giving one expression
    # the leverage of three independent measurements.
    weights *= [0.5 if n.startswith("mouth_") else 1. for n in names]
    root = np.sqrt(weights[:, None])
    shape = obj.copy()

    def residual(x):
        shape[:, 1] = .01 + (obj[:, 1] - .01) * x[6]
        uv, _ = cv2.projectPoints(shape, x[:3], x[3:6], K, None)
        return np.r_[((uv[:, 0] - img) * root / scale_px).ravel(), .24 * (x[6] - 1.)]

    seed = np.r_[pose["rvec"].ravel(), pose["tvec"].ravel(), 1.]
    try:
        fit = least_squares(residual, seed, bounds=([-np.inf]*6 + [.68], [np.inf]*6 + [1.25]),
                            max_nfev=30)
    except (ValueError, cv2.error, np.linalg.LinAlgError):
        return
    x = fit.x
    if not fit.success or not np.isfinite(x).all():
        return
    # Height and yaw can trade off strongly in stylized art. Use the free
    # solution only as evidence for compression. Keep yaw and roll fixed.
    _, candidate, _ = rotation_to_angles(cv2.Rodrigues(x[:3])[0])
    direction = np.sign(pose["pitch"])
    if x[6] >= .95 or candidate * direction >= abs(pose["pitch"]):
        return
    # Shrink the correction toward the rigid fit and avoid crossing horizontal.
    pitch = pose["pitch"] + .65 * (direction * max(0., candidate * direction) - pose["pitch"])
    height = 1. + .65 * (x[6] - 1.)
    shape[:, 1] = .01 + (obj[:, 1] - .01) * height
    rot = angles_to_rotation(pose["yaw"], pitch, pose["roll"])
    rvec = cv2.Rodrigues(rot)[0]

    def translation_error(t):
        uv, _ = cv2.projectPoints(shape, rvec, t, K, None)
        return ((uv[:, 0] - img) * root).ravel()

    trans = least_squares(translation_error, seed[3:6], method="lm", max_nfev=20)
    if not trans.success or np.min(shape @ rot[2] + trans.x[2]) <= 0:
        return
    if 2 * trans.cost >= np.sum(residual(seed)**2) * scale_px**2:
        return
    uv, _ = cv2.projectPoints(shape, rvec, trans.x, K, None)
    pose.update(pitch=pitch, height=float(height), weights=dict(zip(names, weights.tolist())),
                rvec=rvec, tvec=trans.x[:, None],
                rel_error=float(np.linalg.norm(uv[:, 0] - img, axis=1).mean() / scale_px))


def solve_pose(pts: dict, template: dict, K: np.ndarray, *, weighted=False, robust=False, adaptive=False) -> dict | None:
    names = [n for n in template if n in pts]
    if len(names) < 6:
        return None
    obj = np.array([template[n] for n in names], dtype=np.float64)
    img = np.array([pts[n][0] for n in names], dtype=np.float64)

    # Scale reference: pixel distance between eye centers if available, else point spread.
    if all(k in pts for k in ("eye_l_outer", "eye_l_inner", "eye_r_outer", "eye_r_inner")):
        el = (pts["eye_l_outer"][0] + pts["eye_l_inner"][0]) / 2
        er = (pts["eye_r_outer"][0] + pts["eye_r_inner"][0]) / 2
        scale_px = float(np.linalg.norm(er - el))
    else:
        scale_px = float(np.ptp(img, axis=0).max()) / 1.5
    scale_px = max(scale_px, 1e-6)

    candidates = []
    try:
        ok, rvec, tvec = cv2.solvePnP(obj, img, K, None, flags=cv2.SOLVEPNP_SQPNP)
        if ok:
            candidates.append((rvec, tvec))
    except cv2.error:
        pass

    # Iterative solve from a frontal initial guess: helps avoid mirrored pitch solutions.
    f = K[0, 0]
    z0 = f * 1.0 / scale_px
    center = img.mean(0)
    t0 = np.array([[(center[0] - K[0, 2]) * z0 / f], [(center[1] - K[1, 2]) * z0 / f], [z0]])
    ok, rvec, tvec = cv2.solvePnP(obj, img, K, None, np.zeros((3, 1)), t0.copy(),
                                  useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE)
    if ok:
        candidates.append((rvec, tvec))

    weights = np.clip([pts[n][1] for n in names], 0., 1.)
    if not weighted:
        weights = np.ones(len(names))
    refine = weighted and np.ptp(weights) > 1e-8 and np.count_nonzero(weights) >= 6
    # A common Huber cutoff for all seeds. Scale with face size and typical
    # template mismatch so natural proportions do not trigger aggressive rejection.
    cutoff = None
    if robust and len(names) >= 8 and np.count_nonzero(weights) >= 8:
        medians = []
        for rv, tv in candidates:
            if tv[2, 0] > 0:
                uv, _ = cv2.projectPoints(obj, rv, tv, K, None)
                medians.append(np.median(np.linalg.norm(uv[:, 0] - img, axis=1)))
        if medians:
            cutoff = max(1., .035 * scale_px, 2.5 * min(medians))

    results = []
    for rvec, tvec in candidates:
        if tvec[2, 0] <= 0:  # head behind camera
            continue
        if refine:
            rvec, tvec = refine_weighted(obj, img, K, rvec, tvec, weights)
        proj, _ = cv2.projectPoints(obj, rvec, tvec, K, None)
        distances = np.linalg.norm(proj[:, 0] - img, axis=1)
        effective = weights
        if cutoff is not None:
            # One multiplier per 2D point keeps influence independent of image roll.
            for _ in range(4):
                updated = weights * (cutoff / np.maximum(distances, cutoff))
                if np.max(np.abs(updated - effective)) < .001:
                    break
                effective = updated
                rvec, tvec = refine_weighted(obj, img, K, rvec, tvec, effective)
                proj, _ = cv2.projectPoints(obj, rvec, tvec, K, None)
                distances = np.linalg.norm(proj[:, 0] - img, axis=1)
        # Keep the public fit error comparable to existing CSV thresholds.
        err = float(distances.mean() / scale_px)
        score = float(np.sqrt(np.average(distances**2, weights=weights)) / scale_px) if refine else err
        if cutoff is not None:
            loss = distances**2 - np.maximum(distances - cutoff, 0.)**2
            score = float(np.sqrt(np.average(loss, weights=weights)) / scale_px)
        rot = cv2.Rodrigues(rvec)[0]
        yaw, pitch, roll = rotation_to_angles(rot)
        results.append(dict(yaw=yaw, pitch=pitch, roll=roll, rel_error=err, score=score,
                            rvec=rvec, tvec=tvec, names=names, weights=dict(zip(names, effective.tolist()))))
    if not results:
        return None

    results.sort(key=lambda r: r["score"])
    best = results[0]
    # Flag when two solutions fit about equally well but disagree a lot.
    best["ambiguous"] = any(
        r["score"] <= best["score"] * 1.15 + 0.01
        and max(abs(r["yaw"] - best["yaw"]), abs(r["pitch"] - best["pitch"])) > 15
        for r in results[1:]
    )
    best.pop("score")
    best["n_points"] = len(names)
    if adaptive:
        adapt_height(best, names, obj, img, K, scale_px)
    return best


def heuristic_angles(pts: dict, template: dict) -> tuple[float | None, float | None]:
    """Simple 2D cross-check: roll from the eye line, yaw from nose offset."""
    need = ("eye_l_outer", "eye_l_inner", "eye_r_outer", "eye_r_inner")
    if not all(k in pts for k in need):
        return None, None
    el = (pts["eye_l_outer"][0] + pts["eye_l_inner"][0]) / 2
    er = (pts["eye_r_outer"][0] + pts["eye_r_inner"][0]) / 2
    d = er - el
    roll = math.degrees(math.atan2(d[1], d[0]))
    if "nose" not in pts:
        return None, roll
    eye_dist = np.linalg.norm(d)
    u = d / eye_dist
    offset = float((pts["nose"][0] - (el + er) / 2) @ u) / eye_dist
    t = template
    eye_z = (t["eye_l_outer"][2] + t["eye_l_inner"][2] + t["eye_r_outer"][2] + t["eye_r_inner"][2]) / 4
    depth = eye_z - t["nose"][2]  # how far the nose sticks out past the eyes
    yaw = math.degrees(math.atan2(offset, depth)) if depth > 1e-6 else None
    return yaw, roll


# ---------------------------------------------------------------------------
# Turned pictures: the detector only knows upright faces, so upside-down and
# sideways heads are looked for in the picture turned by 90/180/270 degrees.
# A turn is clockwise on screen (the same sense as roll): 90 = cv2.ROTATE_90_CLOCKWISE.
# ---------------------------------------------------------------------------

TURNS = (0, 90, 180, 270)
# Floor for turned readings. A 500-picture pilot found turned junk (legs, props, dark blobs)
# with few confident landmarks; the real turned heads scored >= 0.8 with >= 5 named points.
TURN_MIN_SCORE = 0.8
TURN_MIN_POINTS = 5
_ROTATE = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}


def turn_image(img: np.ndarray, turn: int) -> np.ndarray:
    return cv2.rotate(img, _ROTATE[turn]) if turn else img


def points_back(pts: np.ndarray, turn: int, w: int, h: int) -> np.ndarray:
    """Points (x, y, ...) in the turned picture -> the original w x h picture. Extra columns are kept."""
    out = np.array(pts, dtype=np.float64, copy=True)
    u, v = out[:, 0].copy(), out[:, 1].copy()
    if turn == 90:
        out[:, 0], out[:, 1] = v, h - u
    elif turn == 180:
        out[:, 0], out[:, 1] = w - u, h - v
    elif turn == 270:
        out[:, 0], out[:, 1] = w - v, u
    return out


def box_back(box, turn: int, w: int, h: int) -> list[float]:
    """Box (x0, y0, x1, y1[, score]) in the turned picture -> (x0, y0, x1, y1) in the original picture."""
    p = points_back(np.array([[box[0], box[1]], [box[2], box[3]]], dtype=np.float64), turn, w, h)
    return [float(v) for v in (*p.min(0), *p.max(0))]


def _wrap(angle: float) -> float:
    return (angle + 180.) % 360. - 180.


def pose_back(pose: dict, turn: int) -> dict:
    """A pose solved in the turned picture -> the same head in the original picture.

    Turning the picture rotates the camera about its optical axis, so the head rotation
    is mapped as a matrix (R_orig = Rz(-turn) @ R_turned), as the straighten step in
    pose_net does. In our yaw/pitch/roll convention yaw and pitch give the facing
    direction on screen, so they change too: 180 negates them, 90/270 swap them.
    rvec/tvec, when present, are mapped for the original picture's camera_matrix.
    """
    out = dict(pose)
    if not turn:
        return out
    undo = angles_to_rotation(0., 0., -turn)
    rot = undo @ angles_to_rotation(pose["yaw"], pose["pitch"], pose["roll"])
    yaw, pitch, roll = rotation_to_angles(rot)
    out.update(yaw=float(yaw), pitch=float(pitch), roll=_wrap(float(roll)))
    if "rvec" in pose:
        out["rvec"] = cv2.Rodrigues(undo @ cv2.Rodrigues(np.asarray(pose["rvec"], dtype=np.float64))[0])[0]
    if "tvec" in pose:
        out["tvec"] = undo @ np.asarray(pose["tvec"], dtype=np.float64).reshape(3, 1)
    return out


def heuristic_back(h_yaw: float | None, h_roll: float | None, turn: int) -> tuple[float | None, float | None]:
    """The 2D cross-check in the original picture. Roll turns back; yaw keeps its meaning
    (nose toward image right) only for 180, where it flips. A sideways head has no
    image-frame yaw estimate from the eye line, so it is left out."""
    if not turn:
        return h_yaw, h_roll
    roll = None if h_roll is None else _wrap(h_roll - turn)
    yaw = -h_yaw if (turn == 180 and h_yaw is not None) else None
    return yaw, roll


def _iou(a, b) -> float:
    ix = max(0., min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0., min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy
    return ix * iy / union if union > 0 else 0.


def detect_faces(detector, img: np.ndarray, turns: bool, min_score: float, margin: float = 0.2,
                 landmark_min_score: float = 0.3) -> list[dict]:
    """Faces with score >= min_score, optionally also looked for in the turned picture.

    Each face: bbox (original picture, + score), keypoints (in `view`), turn, view (the
    picture the face was found in). Without turns this is the detector's upright list.
    A turned reading takes part only when it scores >= TURN_MIN_SCORE and has
    >= TURN_MIN_POINTS named landmarks at landmark_min_score in its view; the rest are
    dropped first (legs, props and dark blobs read turned). A turned reading wins its
    overlap group (IoU > 0.3 with upright readings, in the original picture) only when
    it scores >= the best upright reading + margin. Faces keep the upright order; a
    turned winner takes the index of the upright face it beat; faces found only when
    turned are appended, best first.
    """
    raw = detector(img)
    faces = [{**f, "turn": 0, "view": img} for f in raw if f["bbox"][4] >= min_score]
    if not turns:
        return faces
    h, w = img.shape[:2]
    candidates = []
    for turn in TURNS[1:]:
        view = turn_image(img, turn)
        for f in detector(view):
            score = float(f["bbox"][4])
            if (score >= max(min_score, TURN_MIN_SCORE)
                    and len(semantic_points(f["keypoints"], landmark_min_score)) >= TURN_MIN_POINTS):
                box = np.array([*box_back(f["bbox"], turn, w, h), score])
                candidates.append({**f, "bbox": box, "turn": turn, "view": view})
    # The same head often shows up at several turns: keep its best turned reading.
    candidates.sort(key=lambda f: -f["bbox"][4])
    kept: list[dict] = []
    for c in candidates:
        if all(_iou(c["bbox"], k["bbox"]) <= 0.3 for k in kept):
            kept.append(c)
    upright = [f["bbox"] for f in raw]
    slot = {id(f["bbox"]): i for i, f in enumerate(faces)}   # upright reading -> face index
    taken: set[int] = set()
    appended = []
    for c in kept:
        rivals = [b for b in upright if _iou(c["bbox"], b) > 0.3]
        best = max(rivals, key=lambda b: b[4], default=None)
        if best is not None and c["bbox"][4] < best[4] + margin - 1e-9:
            continue   # upright wins ties and near-ties
        i = slot.get(id(best)) if best is not None else None
        if i is not None and i not in taken:
            faces[i] = c
            taken.add(i)
        else:
            appended.append(c)
    return faces + appended


# ---------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------

def draw_overlay(img, face, pts, pose, template, K, show_indices):
    out = img.copy()
    s = max(1, round(max(img.shape[:2]) / 700))
    x0, y0, x1, y1 = face["bbox"][:4].astype(int)
    cv2.rectangle(out, (x0, y0), (x1, y1), (255, 200, 0), s)

    for i, (x, y, sc) in enumerate(face["keypoints"]):
        cv2.circle(out, (int(x), int(y)), 2 * s, (0, 255, 0) if sc >= 0.3 else (0, 0, 255), -1)
        if show_indices:
            cv2.putText(out, str(i), (int(x) + 3 * s, int(y)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.3 * s, (255, 255, 255), s)

    if pose is None:
        cv2.putText(out, "no pose", (x0, max(0, y0 - 6 * s)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5 * s, (0, 0, 255), s)
        return out

    rvec, tvec = pose["rvec"], pose["tvec"]
    obj = np.array([template[n] for n in pose["names"]], dtype=np.float64)
    proj, _ = cv2.projectPoints(obj, rvec, tvec, K, None)
    for p in proj[:, 0]:
        cv2.circle(out, (int(p[0]), int(p[1])), 4 * s, (255, 0, 255), s)

    # Head axes from the nose: red = head right, green = head up, blue = facing direction.
    origin = np.array(template["nose"], dtype=np.float64)
    axes = np.array([origin, origin + [0.6, 0, 0], origin + [0, -0.6, 0], origin + [0, 0, -0.8]])
    ap, _ = cv2.projectPoints(axes, rvec, tvec, K, None)
    ap = ap[:, 0].astype(int)
    for end, color in zip(ap[1:], [(0, 0, 255), (0, 255, 0), (255, 0, 0)]):
        cv2.arrowedLine(out, tuple(ap[0]), tuple(end), color, 2 * s, tipLength=0.2)

    label = f"Y{pose['yaw']:+.0f} P{pose['pitch']:+.0f} R{pose['roll']:+.0f} e{pose['rel_error']:.2f}"
    if pose.get("ambiguous"):
        label += " ?"
    cv2.putText(out, label, (x0, max(12 * s, y0 - 6 * s)), cv2.FONT_HERSHEY_SIMPLEX,
                0.5 * s, (0, 0, 0), 3 * s)
    cv2.putText(out, label, (x0, max(12 * s, y0 - 6 * s)), cv2.FONT_HERSHEY_SIMPLEX,
                0.5 * s, (255, 255, 255), s)
    return out


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def write_report(out_dir: Path, rows: list[dict]) -> None:
    cards = []
    for r in rows:
        def fmt(v):
            return "-" if v is None or v == "" else f"{float(v):+.1f}"
        flag = " ambiguous" if r["ambiguous"] else ""
        cards.append(f"""
<div class="card{flag}">
  <img src="{html.escape(r['overlay'])}" loading="lazy">
  <div class="name">{html.escape(r['image'])} #{r['face']}</div>
  <table>
    <tr><th></th><th>yaw</th><th>pitch</th><th>roll</th></tr>
    <tr><td>PnP</td><td>{fmt(r['yaw'])}</td><td>{fmt(r['pitch'])}</td><td>{fmt(r['roll'])}</td></tr>
    <tr><td>2D</td><td>{fmt(r['heur_yaw'])}</td><td></td><td>{fmt(r['heur_roll'])}</td></tr>
  </table>
  <div class="meta">fit error {r['rel_error'] if r['rel_error'] != '' else '-'} · points {r['n_points']}{' · ambiguous' if r['ambiguous'] else ''}</div>
</div>""")
    page = f"""<!doctype html><meta charset="utf-8"><title>Head pose results</title>
<style>
body{{font:13px system-ui,sans-serif;background:#16181d;color:#ddd;margin:0;padding:16px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(280px,1fr));gap:12px}}
.card{{background:#22252c;border-radius:8px;padding:8px}}
.card.ambiguous{{outline:2px solid #d9a13b}}
img{{width:100%;border-radius:4px;display:block}}
.name{{margin:6px 0;word-break:break-all;color:#fff}}
table{{width:100%;border-collapse:collapse;text-align:right}} td:first-child,th:first-child{{text-align:left;color:#999}}
.meta{{color:#999;margin-top:4px}}
</style>
<h2>Head pose results ({len(rows)} faces)</h2>
<p>Magenta circles = template reprojection (should sit on the landmarks). Arrows: red = head right, green = head up, blue = facing direction.</p>
<div class="grid">{''.join(cards)}</div>"""
    (out_dir / "report.html").write_text(page, encoding="utf-8")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def collect_images(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    return sorted(p for p in path.rglob("*") if p.suffix.lower() in IMAGE_EXTS)


# ---------------------------------------------------------------------------
# Per-image work. Runs in the main process (1 worker) or in each worker process;
# every process loads its own detector once.
# ---------------------------------------------------------------------------

_WORKER: dict = {}


def _process_alive(pid: int) -> bool:
    if sys.platform == "win32":
        import ctypes
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        code = ctypes.c_ulong()
        kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
        kernel32.CloseHandle(handle)
        return code.value == 259  # STILL_ACTIVE
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def acquire_lock(path: Path) -> None:
    """Refuse to run two measurements on the same output folder (they'd duplicate work and rows)."""
    import atexit

    if path.exists():
        try:
            pid = int(path.read_text().strip())
        except ValueError:
            pid = 0
        if pid and pid != os.getpid() and _process_alive(pid):
            raise SystemExit(f"Another estimate_pose.py (PID {pid}) is already writing to {path.parent}. "
                             f"Wait for it, or stop it with Ctrl+C in its terminal (progress is saved).")
    path.write_text(str(os.getpid()))
    atexit.register(lambda: path.unlink(missing_ok=True))


def _init_worker(detector_name: str, device: str, threads: int, template: dict, opts: dict) -> None:
    import torch
    from anime_face_detector import create_detector

    torch.set_num_threads(threads)
    cv2.setNumThreads(1)  # parallelism comes from the workers, not OpenCV
    _WORKER.update(detector=create_detector(detector_name, device=device), template=template, opts=opts)


def _analyze(job: tuple[str, str], img: np.ndarray | None = None) -> tuple[str, list[dict] | None]:
    key, path = job
    o, template = _WORKER["opts"], _WORKER["template"]
    if img is None:
        img = read_image(Path(path))
    if img is None:
        return key, None
    turns = o.get("turns", False)
    faces = detect_faces(_WORKER["detector"], img, turns, o["min_face_score"], landmark_min_score=o["min_score"])
    K = camera_matrix(img.shape[1], img.shape[0], o["focal_scale"])
    overlay = img
    out_name = key.replace("/", "__").rsplit(".", 1)[0] + ".png"
    rows = []
    for i, face in enumerate(faces):
        turn = face["turn"]
        # A turned face is solved in the picture it was found in, then mapped back.
        view_K = camera_matrix(face["view"].shape[1], face["view"].shape[0], o["focal_scale"]) if turn else K
        pts = semantic_points(face["keypoints"], o["min_score"])
        pose = solve_pose(pts, template, view_K, weighted=o["weighted"], robust=o["robust"], adaptive=o["adaptive"])
        h_yaw, h_roll = heuristic_angles(pts, template)
        if turn:
            pose = pose_back(pose, turn) if pose else None
            h_yaw, h_roll = heuristic_back(h_yaw, h_roll, turn)
        elif o["overlay_dir"]:   # overlays only for upright faces
            overlay = draw_overlay(overlay, face, pts, pose, template, K, o["show_indices"])
        row = {
            "image": key,
            "face": i,
            "det_score": round(float(face["bbox"][4]), 3),
            "bbox": " ".join(str(round(float(v))) for v in face["bbox"][:4]),
            "n_points": pose["n_points"] if pose else len(pts),
            "yaw": round(pose["yaw"], 1) if pose else "",
            "pitch": round(pose["pitch"], 1) if pose else "",
            "roll": round(pose["roll"], 1) if pose else "",
            "rel_error": round(pose["rel_error"], 3) if pose else "",
            "ambiguous": bool(pose and pose["ambiguous"]),
            "heur_yaw": round(h_yaw, 1) if h_yaw is not None else "",
            "heur_roll": round(h_roll, 1) if h_roll is not None else "",
            "overlay": f"overlays/{out_name}" if o["overlay_dir"] else "",
        }
        if turns:
            row["turn"] = turn
        rows.append(row)
    if o["overlay_dir"]:
        write_image(Path(o["overlay_dir"]) / out_name, overlay)
    return key, rows


def _analyze_job(job: tuple[str, str]) -> tuple[str, list[dict] | None]:
    return _analyze(job)


def _prefetch(jobs, depth: int = 8, threads: int = 3):
    """Decode images on background threads so the detector (especially a GPU) isn't waiting on disk/JPEG."""
    import queue
    import threading
    from concurrent.futures import ThreadPoolExecutor

    q: queue.Queue = queue.Queue(maxsize=depth)
    done = object()

    def feed():
        with ThreadPoolExecutor(threads) as ex:
            pending = []
            for job in jobs:
                pending.append((job, ex.submit(read_image, Path(job[1]))))
                if len(pending) >= depth:
                    j, fut = pending.pop(0)
                    q.put((j, fut.result()))
            for j, fut in pending:
                q.put((j, fut.result()))
        q.put(done)

    threading.Thread(target=feed, daemon=True).start()
    while (item := q.get()) is not done:
        job, img = item
        yield job, img if img is not None else None


def _check_turn_column(results_path: Path, turns: bool) -> None:
    """Refuse to mix runs with and without --turns in one results.csv (columns would shift or vanish)."""
    if not results_path.exists():
        return
    with open(results_path, encoding="utf-8") as fh:
        header = next(csv.reader(fh), [])
    if not header:
        return
    if turns and "turn" not in header:
        raise SystemExit(f"{results_path} was written without --turns (no turn column). Use a new output "
                         f"folder for --turns, or --overwrite to remeasure everything.")
    if not turns and "turn" in header:
        raise SystemExit(f"{results_path} was written with --turns (it has a turn column). Add --turns, "
                         f"use a new output folder, or --overwrite to remeasure everything.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", type=Path, help="image file or folder")
    ap.add_argument("-o", "--out", type=Path, default=Path("results"), help="output folder")
    ap.add_argument("--adaptive", action="store_true", help="fit vertical facial proportions")
    ap.add_argument("--robust", action="store_true", help="reduce influence of inconsistent landmarks")
    ap.add_argument("--weighted", action="store_true", help="refine poses with landmark confidence")
    ap.add_argument("--template", type=Path, help="JSON file overriding the 3D template points")
    ap.add_argument("--detector", default="yolov3", choices=["yolov3", "faster-rcnn"])
    ap.add_argument("--device", default=None, help="cpu or cuda:0 (default: auto)")
    ap.add_argument("--min-score", type=float, default=0.3, help="minimum landmark confidence")
    ap.add_argument("--min-face-score", type=float, default=0.5, help="minimum face detection confidence")
    ap.add_argument("--focal-scale", type=float, default=3.0,
                    help="focal length as a multiple of image size (bigger = flatter perspective)")
    ap.add_argument("--show-indices", action="store_true", help="draw landmark index numbers")
    ap.add_argument("--no-overlays", action="store_true",
                    help="only write results.csv (skip overlay images and report; use for big batches)")
    ap.add_argument("--overwrite", action="store_true",
                    help="re-process every image (default: skip images already in the output folder)")
    ap.add_argument("--workers", type=int, default=0,
                    help="parallel detector processes (default: 1 on GPU, several on CPU)")
    ap.add_argument("--turns", action="store_true",
                    help="also look for upside-down and sideways faces (detect at 0/90/180/270 degrees); "
                         "adds a turn column to results.csv")
    args = ap.parse_args()

    # Windows consoles can't print many non-ASCII filenames; don't crash on them.
    sys.stdout.reconfigure(errors="replace")

    import torch

    template = dict(DEFAULT_TEMPLATE)
    if args.template:
        template.update({k: tuple(v) for k, v in json.loads(args.template.read_text()).items()})

    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    physical_cores = max(1, (os.cpu_count() or 2) // 2)
    if device.startswith("cuda"):
        # Measured on an RTX 5060 Ti: 1 worker 7.5 img/s, 2 -> 10.6, 3 -> 11.8, 4 -> 12.1.
        # Extra workers keep the GPU fed while others decode images and solve poses on the CPU.
        workers = args.workers or 3
        threads = 2
    else:
        # Measured on an 8-core Ryzen: 6 single-thread processes ~35% faster than 1 process x 8 threads.
        workers = args.workers or max(1, physical_cores - 2)
        threads = max(1, physical_cores // workers)

    all_images = collect_images(args.input)
    if not all_images:
        raise SystemExit(f"No images found in {args.input}")

    def image_key(path: Path) -> str:
        return (path.relative_to(args.input) if args.input.is_dir() else Path(path.name)).as_posix()

    overlay_dir = args.out / "overlays"
    args.out.mkdir(parents=True, exist_ok=True)
    if not args.no_overlays:
        overlay_dir.mkdir(exist_ok=True)

    # Resume: results.csv holds faces found so far; processed.txt lists every image
    # already handled (including ones with no face), so reruns only do new images.
    results_path = args.out / "results.csv"
    processed_path = args.out / "processed.txt"
    fields = RESULT_FIELDS + ["turn"] if args.turns else RESULT_FIELDS
    if not args.overwrite:
        _check_turn_column(results_path, args.turns)
    acquire_lock(args.out / "estimate_pose.lock")
    old_rows: list[dict] = []
    processed: set[str] = set()
    if args.overwrite:
        results_path.unlink(missing_ok=True)
        processed_path.unlink(missing_ok=True)
    else:
        if results_path.exists():
            with open(results_path, encoding="utf-8") as fh:
                reader = csv.DictReader(fh)
                old_rows = list(reader)
                old_fields = reader.fieldnames or []
            # Collapse duplicates (an image measured twice keeps its latest rows).
            latest = {(r["image"].replace("\\", "/"), r["face"]): r for r in old_rows}
            deduped = list(latest.values())
            processed |= {r["image"].replace("\\", "/") for r in deduped}
            if old_fields != fields or len(deduped) != len(old_rows):
                with open(results_path, "w", newline="", encoding="utf-8") as fh:
                    writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore", restval="")
                    writer.writeheader()
                    writer.writerows(deduped)
                if len(deduped) != len(old_rows):
                    print(f"Removed {len(old_rows) - len(deduped):,} duplicate rows from {results_path.name}")
            old_rows = deduped
        if processed_path.exists():
            lines = [line.strip() for line in processed_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            unique = list(dict.fromkeys(lines))
            if len(unique) != len(lines):
                processed_path.write_text("\n".join(unique) + "\n", encoding="utf-8")
            processed |= set(unique)

    images = [p for p in all_images if image_key(p) not in processed]
    print(f"{len(all_images):,} images, {len(all_images) - len(images):,} already processed, "
          f"{len(images):,} to do")

    new_file = not results_path.exists()
    results_fh = open(results_path, "a", newline="", encoding="utf-8")
    results_writer = csv.DictWriter(results_fh, fieldnames=fields)
    if new_file:
        results_writer.writeheader()
    processed_fh = open(processed_path, "a", encoding="utf-8")
    rows = []
    if not images:
        results_fh.close()
        processed_fh.close()
        print("Nothing to do.")
        return

    workers = min(workers, len(images))
    opts = {"turns": args.turns, "adaptive": args.adaptive, "robust": args.robust, "weighted": args.weighted, "min_face_score": args.min_face_score, "min_score": args.min_score, "focal_scale": args.focal_scale,
            "show_indices": args.show_indices, "overlay_dir": None if args.no_overlays else str(overlay_dir)}
    init_args = (args.detector, device, threads, template, opts)
    jobs = ((image_key(p), str(p)) for p in images)
    print(f"Loading detector on {device} ({workers} worker{'s' if workers > 1 else ''}, "
          f"{threads} thread{'s' if threads > 1 else ''} each) ...", flush=True)

    if workers == 1:
        _init_worker(*init_args)
        results = (_analyze(job, img) for job, img in _prefetch(jobs))
        pool = None
    else:
        import multiprocessing as mp
        pool = mp.get_context("spawn").Pool(workers, initializer=_init_worker, initargs=init_args)
        results = pool.imap_unordered(_analyze_job, jobs, chunksize=2)

    start = time.time()
    try:
        for n, (key, new_rows) in enumerate(results, 1):
            name = key.rsplit("/", 1)[-1]
            elapsed = time.time() - start
            rate = n / elapsed if elapsed > 0 else 0
            eta = (len(images) - n) / rate if rate else 0
            progress = f"{rate:.1f} img/s, ETA {eta / 60:.0f} min"
            if new_rows is None:
                print(f"[{n}/{len(images)}] {name}: could not read  ({progress})")
                continue
            rows.extend(new_rows)
            # Written per image, so an interrupted run keeps its progress.
            results_writer.writerows(new_rows)
            results_fh.flush()
            processed_fh.write(key + "\n")
            processed_fh.flush()
            summary = ", ".join(
                f"Y{r['yaw']} P{r['pitch']} R{r['roll']}" if r["yaw"] != "" else "no pose" for r in new_rows
            ) or "no faces"
            print(f"[{n}/{len(images)}] {name}: {summary}  ({progress})")
    finally:
        if pool is not None:
            pool.terminate()
        results_fh.close()
        processed_fh.close()
    elapsed = time.time() - start
    print(f"Done in {elapsed / 60:.1f} min ({len(images) / max(elapsed, 1e-6):.1f} img/s)")
    all_rows = old_rows + rows
    if args.no_overlays:
        print(f"\n{len(rows)} new faces from {len(images)} images ({len(all_rows)} total) -> {results_path}")
    else:
        write_report(args.out, all_rows)
        print(f"\n{len(rows)} new faces from {len(images)} images ({len(all_rows)} total) -> {args.out / 'report.html'}")


if __name__ == "__main__":
    main()

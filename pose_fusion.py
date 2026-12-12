"""Combine the landmark solver and the pose network into one angle and one confidence.

Two estimators that fail in different places:
  solver   landmarks + 3D template (estimate_pose.py). Precise on clear, front-ish faces;
           fails or flips on side views and strong tilts, and is thrown by odd proportions.
  network  pose_net.py, looks at the whole head. Covers side views and tilts; a little
           less precise on easy faces.

Rules (constants below were chosen on held-out renders and the human labels, see eval_fusion.py):
  * both present and close      -> blend them; their agreement is the main confidence signal
  * both present, far apart     -> take the network (the solver is the one that breaks badly)
  * only one present            -> take it, with lower confidence
Confidence is a 0-100 rank, not a probability.
"""

from __future__ import annotations

import math

import numpy as np

import estimate_pose as ep

PITCH_BIAS = 3.0      # the solver reads pitch this many degrees too high (renders and human labels agree)
AGREE = 20.0          # degrees: closer than this, blend
NET_WEIGHT = (0.5, 0.5, 0.2)   # network share of yaw, pitch, roll in a blend (the eye line gives the solver a precise roll)


def solver_score(row: dict) -> tuple[float, list[str]]:
    """The solver's own 0-100 rank (same formula as the original app.assess_pose)."""
    if not row or not row.get("yaw"):
        return 0.0, ["No landmark pose"]
    points, error = int(row["n_points"]), float(row["rel_error"])
    score = 100 - 350 * error - 9 * (11 - points)
    reasons = []
    if points < 10:
        reasons.append(f"{points} landmarks")
    if error > .09:
        reasons.append("Poor template fit")
    if str(row["ambiguous"]) == "True":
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
    return max(0.0, score), reasons


def gap_deg(a, b) -> float:
    r = ep.angles_to_rotation(*a).T @ ep.angles_to_rotation(*b)
    return math.degrees(math.acos(np.clip((np.trace(r) - 1) / 2, -1, 1)))


def blend(a, b, w_b):
    """Move from a toward b, axis by axis. w_b is one weight or (yaw, pitch, roll) weights;
    0 keeps a, 1 gives b. Only used when the two are close, where per-axis mixing is safe."""
    w = (w_b,) * 3 if isinstance(w_b, (int, float)) else w_b
    return tuple(x + wi * ((y - x + 180) % 360 - 180) for x, y, wi in zip(a, b, w))


def fuse(solver: dict | None, net, flip_gap: float | None, det_score: float = 1.0, *,
         agree: float = AGREE, net_weight=NET_WEIGHT, pitch_bias: float = PITCH_BIAS) -> dict | None:
    """solver: results.csv-style row (or None); net: (yaw, pitch, roll) or None.

    Returns dict(yaw, pitch, roll, conf, source, gap, reasons) or None when there is nothing.
    """
    has_solver = bool(solver and solver.get("yaw") not in ("", None))
    s_ang = None
    if has_solver:
        s_ang = (float(solver["yaw"]), float(solver["pitch"]) - pitch_bias, float(solver["roll"]))
        s_score, s_reasons = solver_score(solver)
    if net is None and not has_solver:
        return None
    reasons: list[str] = []
    if net is None:
        conf = min(s_score, 70.0)
        return dict(zip(("yaw", "pitch", "roll"), s_ang), conf=round(conf), source="solver", gap=None,
                    reasons=s_reasons + ["No network estimate"])
    net = tuple(float(v) for v in net)
    wobble = float(flip_gap or 0.0)
    if not has_solver:
        conf = 72 - 2.0 * wobble
        reasons.append("Network only (landmarks failed)")
        ang, source, gap = net, "network", None
    else:
        gap = gap_deg(s_ang, net)
        if gap <= agree:
            ang, source = blend(s_ang, net, net_weight), "both"
            conf = 100 - 1.6 * gap - 1.0 * wobble - 0.12 * (100 - s_score)
        else:
            ang, source = net, "network"
            conf = 62 - 0.5 * (gap - agree) - 2.0 * wobble
            reasons.append(f"Solver and network differ by {gap:.0f}°")
        reasons += [r for r in s_reasons if r != "Weak face detection"]
    if wobble > 8:
        reasons.append(f"Mirror check differs by {wobble:.0f}°")
    if det_score < .9:
        conf -= 15
        reasons.append("Weak face detection")
    return dict(zip(("yaw", "pitch", "roll"), (float(v) for v in ang)), conf=int(max(0, min(100, round(conf)))),
                source=source, gap=None if gap is None else round(gap, 1), reasons=reasons)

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

from manneko.pose import estimate_pose as ep

PITCH_BIAS = 3.0      # the solver reads pitch this many degrees too high (renders and human labels agree)
AGREE = 20.0          # degrees: closer than this, blend
NET_WEIGHT = (0.5, 0.5, 0.2)   # network share of yaw, pitch, roll in a blend (the eye line gives the solver a precise roll)
HQ_SOLVER_SHARE = {"pixiv": .25, "osu": .125}  # maximum solver share of yaw and pitch


def solver_score(row: dict) -> tuple[float, list[str]]:
    """The solver's own 0-100 rank (same formula as the original app.assess_pose)."""
    if not row or row.get("yaw") in ("", None):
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


def solver_angles(row):
    return float(row["yaw"]), float(row["pitch"]) - PITCH_BIAS, float(row["roll"])


def fuse_v4(solver, net, flip_gap, det_score=1.0, turns=0, view_gap=None):
    """V4 only. Fade the solver out on weak fits, side views and large disagreements."""
    if net is None:
        return fuse(solver, None, flip_gap, det_score)
    net = tuple(map(float, net))
    wobble = float(flip_gap or 0)
    angles, gap, source = net, None, "network"
    if solver and solver.get("yaw") not in ("", None):
        s = solver_angles(solver)
        gap = gap_deg(s, net)
        score, reasons = solver_score(solver)
        # At most 70% solver yaw/pitch and 80% roll. Stop mixing near gimbal lock.
        trust = min(1., score / 60)
        for margin in ((40-gap)/20, (75-abs(net[0]))/30, (65-abs(net[1]))/25):
            trust *= max(0., min(1., margin))
        if trust > 0:
            angles = blend(net, s, (.7*trust, .7*trust, .8*trust))
            angles = tuple((a + 180) % 360 - 180 for a in angles)
            source = "both"
        if gap > 20:
            reasons.append(f"Solver and network differ by {gap:.0f}°")
        conf = 100 - 1.2*min(gap, 60) - .22*(100-score) - 1.5*wobble
        if gap >= 25:
            conf = min(conf, 59)
    else:
        reasons = ["Network only (landmarks failed)"]
        conf = 69 - 2*wobble
    if turns:
        reasons.append(f"Recovered using a {90 * int(turns)}° rotated view")
        conf = min(conf, 79)
    if view_gap is not None and np.isfinite(view_gap) and view_gap > 10:
        reasons.append(f"Nearest rotated view differs by {view_gap:.0f}°")
        conf -= min(40, view_gap-10)
    if wobble > 8:
        reasons.append(f"Mirror check differs by {wobble:.0f}°")
    if det_score < .9:
        conf -= 15
        if "Weak face detection" not in reasons:
            reasons.append("Weak face detection")
    return dict(zip(("yaw", "pitch", "roll"), angles), conf=int(max(0, round(conf))),
                source=source, gap=None if gap is None else round(gap, 1), reasons=reasons)


def blend(a, b, w_b):
    """Move from a toward b, axis by axis. w_b is one weight or (yaw, pitch, roll) weights;
    0 keeps a, 1 gives b. Only used when the two are close, where per-axis mixing is safe."""
    w = (w_b,) * 3 if isinstance(w_b, (int, float)) else w_b
    return tuple(x + wi * ((y - x + 180) % 360 - 180) for x, y, wi in zip(a, b, w))


def adaptive_blend(solver_pose, net, score, origin):
    """For an already accepted HQ blend, scale the landmark contribution by fit quality."""
    trust = max(0., min(1., score / 80.))
    if not trust:
        return net, "network"
    # The eye line gives a stronger roll cue than the template gives for yaw or pitch.
    share = HQ_SOLVER_SHARE[origin] * trust
    angles = blend(net, solver_pose, (share, share, .8 * trust))
    return tuple((a + 180) % 360 - 180 for a in angles), "both"


def fuse(solver: dict | None, net, flip_gap: float | None, det_score: float = 1.0, *,
         agree: float = AGREE, net_weight=NET_WEIGHT, pitch_bias: float = PITCH_BIAS,
         agreement_net=None, adaptive_origin=None) -> dict | None:
    """solver: results.csv-style row (or None); net: (yaw, pitch, roll) or None.

    agreement_net optionally supplies the baseline angles for the gap, confidence
    and blend decision. The final angle always uses the supplied net prediction.
    adaptive_origin opts a known HQ source into the per-library weights.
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
        gap = gap_deg(s_ang, net if agreement_net is None else agreement_net)
        if gap <= agree:
            if adaptive_origin in HQ_SOLVER_SHARE:
                ang, source = adaptive_blend(s_ang, net, s_score, adaptive_origin)
            else:
                ang, source = blend(s_ang, net, net_weight), "both"
                ang = tuple((a + 180) % 360 - 180 for a in ang)
            conf = 100 - 1.6 * gap - 1.0 * wobble - 0.12 * (100 - s_score)
        else:
            ang, source = net, "network"
            conf = 62 - 0.5 * (gap - agree) - 2.0 * wobble
            label = "network" if agreement_net is None else "baseline network"
            reasons.append(f"Solver and {label} differ by {gap:.0f}°")
        reasons += [r for r in s_reasons if r != "Weak face detection"]
    if wobble > 8:
        reasons.append(f"Mirror check differs by {wobble:.0f}°")
    if det_score < .9:
        conf -= 15
        reasons.append("Weak face detection")
    return dict(zip(("yaw", "pitch", "roll"), (float(v) for v in ang)), conf=int(max(0, min(100, round(conf)))),
                source=source, gap=None if gap is None else round(gap, 1), reasons=reasons)

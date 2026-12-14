"""Sanity check for estimate_pose.py without the detector.

Projects the 3D template at known angles into fake 28-point landmarks, then checks
that the solver recovers those angles and that the signs match the documented
convention (yaw+ = image right, pitch+ = up, roll+ = clockwise).

    python -m tests.test_synthetic
"""

import numpy as np

from manneko.pose.estimate_pose import (DEFAULT_TEMPLATE, angles_to_rotation, camera_matrix,
                                        heuristic_angles, semantic_points, solve_pose)

T = {k: np.array(v) for k, v in DEFAULT_TEMPLATE.items()}


def fake_head_points():
    """3D positions for the 28 detector landmarks, built around the template."""
    p = np.zeros((28, 3))
    p[2] = T["chin"]
    p[0], p[4] = T["chin"] + [-0.9, -0.9, 0.4], T["chin"] + [0.9, -0.9, 0.4]
    p[1], p[3] = T["chin"] + [-0.5, -0.3, 0.2], T["chin"] + [0.5, -0.3, 0.2]
    for idx, c in ((range(5, 8), T["brow_l"]), (range(8, 11), T["brow_r"])):
        for j, i in enumerate(idx):
            p[i] = c + [(j - 1) * 0.15, 0, 0]
    for idx, a, b in ((range(11, 17), T["eye_l_outer"], T["eye_l_inner"]),
                      (range(17, 23), T["eye_r_inner"], T["eye_r_outer"])):
        idx = list(idx)
        # corners at the ends, the rest as upper/lower lid points in between
        p[idx[0]], p[idx[3]] = a, b
        for k, i in enumerate((idx[1], idx[2])):
            t = (k + 1) / 3
            p[i] = a + (b - a) * t + [0, -0.12, 0]
        for k, i in enumerate((idx[4], idx[5])):
            t = (k + 1) / 3
            p[i] = a + (b - a) * t + [0, 0.12, 0]
    p[23] = T["nose"]
    p[24], p[26] = T["mouth_l"], T["mouth_r"]
    p[25], p[27] = T["mouth_c"] + [0, -0.03, 0], T["mouth_c"] + [0, 0.03, 0]
    return p


def project(points3d, yaw, pitch, roll, K, noise=0.0, rng=None):
    R = angles_to_rotation(yaw, pitch, roll)
    cam = points3d @ R.T + [0, 0, 6.0]
    uv = cam[:, :2] / cam[:, 2:] * K[0, 0] + K[:2, 2]
    if noise:
        uv += rng.normal(0, noise, uv.shape)
    return np.hstack([uv, np.ones((28, 1))])


def check_confidence(K, head):
    from manneko.eval.eval_renders import rotation_error

    rng = np.random.default_rng(124)
    errors = []
    outliers = []
    for yaw in (-50, -25, 0, 25, 50):
        for pitch in (-20, 0, 20):
            truth = dict(yaw=yaw, pitch=pitch, roll=10)
            pts = semantic_points(project(head, yaw, pitch, 10, K), .3)
            plain = solve_pose(pts, DEFAULT_TEMPLATE, K)
            equal = solve_pose(pts, DEFAULT_TEMPLATE, K, weighted=True)
            assert all(plain[k] == equal[k] for k in truth)
            clean = {n: (xy, .4 + .05*i) for i, (n, (xy, _)) in enumerate(pts.items())}
            # Projected brow centroids differ slightly from projecting the 3D centroid.
            assert rotation_error(truth, solve_pose(clean, DEFAULT_TEMPLATE, K, weighted=True)) < .1
            for name in pts:
                corrupted = dict(pts)
                corrupted[name] = (pts[name][0] + rng.normal(0, 35, 2), .32)
                pair = [solve_pose(corrupted, DEFAULT_TEMPLATE, K, weighted=w) for w in (False, True)]
                errors.append([rotation_error(truth, p) for p in pair])
                # Confidently wrong landmarks cannot be caught by confidence alone.
                corrupted[name] = (corrupted[name][0], 1.)
                pair = [solve_pose(corrupted, DEFAULT_TEMPLATE, K, weighted=True, robust=r)
                        for r in (False, True)]
                outliers.append([rotation_error(truth, p) for p in pair])
            clean_pose = solve_pose(clean, DEFAULT_TEMPLATE, K, robust=True, weighted=True)
            assert rotation_error(truth, clean_pose) < .1
            sparse = dict(list(clean.items())[:7])
            assert solve_pose(sparse, DEFAULT_TEMPLATE, K, robust=True)["weights"] == dict.fromkeys(sparse, 1.)
    plain, robust = np.mean(outliers, axis=0)
    print(f"{len(outliers)} high-confidence corruptions: {plain:.3f} -> {robust:.3f} deg mean rotation error")
    assert robust < plain
    baseline, weighted = np.mean(errors, axis=0)
    print(f"{len(errors)} low-confidence corruptions: {baseline:.3f} -> {weighted:.3f} deg mean rotation error")
    assert weighted < baseline


def check_height(K):
    import cv2
    import json
    from manneko import ROOT
    from manneko.pose.estimate_pose import scaled_template

    template = json.loads((ROOT / "data/template_fitted.json").read_text())
    for height in (.75, .85, 1.):
        errors = []
        obj = np.array(list(scaled_template(template, height).values()))
        for yaw in (-40, -20, 0, 20, 40):
            for pitch in (-25, -10, 0, 10, 25):
                rot = angles_to_rotation(yaw, pitch, 5)
                uv, _ = cv2.projectPoints(obj, cv2.Rodrigues(rot)[0], np.array([0., 0., 8.]), K, None)
                pts = {n: (xy[0], 1.) for n, xy in zip(template, uv)}
                rigid, adapted = [solve_pose(pts, template, K, adaptive=v) for v in (False, True)]
                assert all(rigid[k] == adapted[k] for k in ("yaw", "roll"))
                assert np.allclose(cv2.Rodrigues(adapted["rvec"])[0],
                                   angles_to_rotation(adapted["yaw"], adapted["pitch"], adapted["roll"]))
                errors.append([abs(p["pitch"] - pitch) for p in (rigid, adapted)])
        before, after = np.mean(errors, axis=0)
        print(f"Height {height:.0%}: pitch error {before:.2f} -> {after:.2f} deg")
        assert after < (before if height < 1 else .01)


def main():
    K = camera_matrix(800, 800, 3.0)
    head = fake_head_points()
    check_confidence(K, head)
    check_height(K)
    rng = np.random.default_rng(0)

    # Sign convention checks, done on the raw geometry (independent of the solver).
    def nose_offset(**kw):
        a = dict(yaw=0, pitch=0, roll=0) | kw
        kps = project(head, a["yaw"], a["pitch"], a["roll"], K)
        eyes_mid = kps[11:23, :2].mean(0)
        return kps[23, :2] - eyes_mid

    assert nose_offset(yaw=30)[0] > nose_offset()[0], "yaw+ should move nose to image right"
    assert nose_offset(pitch=30)[1] < nose_offset()[1], "pitch+ should move nose up"
    kps = project(head, 0, 0, 20, K)
    eye_l, eye_r = kps[11:17, :2].mean(0), kps[17:23, :2].mean(0)
    assert eye_r[1] > eye_l[1], "roll+ (clockwise) should lower the image-right eye"
    print("sign conventions OK")

    cases = [(0, 0, 0), (30, 0, 0), (-30, 0, 0), (0, 20, 0), (0, -20, 0), (0, 0, 25),
             (40, 15, -10), (-50, -20, 15), (60, 10, 5)]
    worst = 0.0
    for noise in (0.0, 1.5):
        print(f"\nlandmark noise = {noise}px")
        for yaw, pitch, roll in cases:
            kps = project(head, yaw, pitch, roll, K, noise, rng)
            pts = semantic_points(kps, 0.3)
            pose = solve_pose(pts, DEFAULT_TEMPLATE, K)
            hy, hr = heuristic_angles(pts, DEFAULT_TEMPLATE)
            err = max(abs(pose["yaw"] - yaw), abs(pose["pitch"] - pitch), abs(pose["roll"] - roll))
            if noise == 0:
                worst = max(worst, err)
            print(f"  true Y{yaw:+4d} P{pitch:+4d} R{roll:+4d} -> "
                  f"Y{pose['yaw']:+6.1f} P{pose['pitch']:+6.1f} R{pose['roll']:+6.1f} "
                  f"(max err {err:4.1f}, fit {pose['rel_error']:.3f}"
                  f"{', ambiguous' if pose['ambiguous'] else ''}) | 2D Y{hy:+6.1f} R{hr:+6.1f}")
    assert worst < 1.0, f"noise-free recovery should be near exact, worst {worst:.2f}"
    print("\nnoise-free recovery OK")


if __name__ == "__main__":
    main()

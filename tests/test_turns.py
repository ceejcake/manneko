"""Turned faces in estimate_pose: picture turns, mapping back, and the merge of turned detections."""

import csv
import io
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

from manneko.pose import estimate_pose as ep

TURNS = (0, 90, 180, 270)


def turn_points(pts, turn, w, h):
    """Where points of a w x h picture land after cv2.rotate (continuous pixel coordinates)."""
    x, y = pts[:, 0], pts[:, 1]
    if turn == 90:      # clockwise
        return np.c_[h - y, x]
    if turn == 180:
        return np.c_[w - x, h - y]
    if turn == 270:     # counterclockwise
        return np.c_[y, w - x]
    return pts.copy()


def turn_box(box, turn, w, h):
    corners = np.array([[box[0], box[1]], [box[2], box[3]]], float)
    p = turn_points(corners, turn, w, h)
    return [*p.min(0), *p.max(0)]


def colour_box(img, colour):
    ys, xs = np.where((img == colour).all(axis=2))
    # Pixel indices -> pixel edges (continuous coordinates).
    return [xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]


class TurnGeometryTest(unittest.TestCase):

    def test_turn_points_helper_matches_turn_image(self):
        # The helper above must agree with what turn_image does to the picture.
        img = np.zeros((200, 300, 3), np.uint8)
        img[40, 70] = (0, 0, 255)
        for turn in TURNS:
            turned = ep.turn_image(img, turn)
            self.assertEqual(turned.shape[:2], (300, 200) if turn in (90, 270) else (200, 300))
            want = turn_points(np.array([[70.5, 40.5]]), turn, 300, 200)[0]
            ys, xs = np.where((turned == (0, 0, 255)).all(axis=2))
            np.testing.assert_allclose([xs[0] + .5, ys[0] + .5], want)

    def test_box_back_roundtrip(self):
        w, h = 300, 200
        img = np.zeros((h, w, 3), np.uint8)
        cv2.rectangle(img, (40, 30), (119, 89), (0, 255, 0), -1)   # pixels 40..119 x 30..89
        want = [40, 30, 120, 90]
        for turn in TURNS:
            found = colour_box(ep.turn_image(img, turn), (0, 255, 0))
            back = ep.box_back(found, turn, w, h)
            self.assertEqual(len(back), 4)
            np.testing.assert_allclose(back, want, atol=1, err_msg=f"turn {turn}")

    def test_points_back_keeps_scores(self):
        w, h = 300, 200
        pts = np.array([[10., 20., .9], [250., 180., .4]])
        for turn in TURNS:
            turned = np.c_[turn_points(pts[:, :2], turn, w, h), pts[:, 2]]
            np.testing.assert_allclose(ep.points_back(turned, turn, w, h), pts, atol=1e-9)

    def test_pose_back_geometry(self):
        template = ep.DEFAULT_TEMPLATE
        names = list(template)
        obj = np.array([template[n] for n in names], float)
        w = h = 400
        K = ep.camera_matrix(w, h, 3.0)
        known = (30., 10., 5.)
        rvec = cv2.Rodrigues(ep.angles_to_rotation(*known))[0]
        tvec = np.array([[0.3], [-0.2], [8.0]])
        uv = cv2.projectPoints(obj, rvec, tvec, K, None)[0][:, 0]
        for turn in TURNS:
            tw, th = (h, w) if turn in (90, 270) else (w, h)
            turned = turn_points(uv, turn, w, h)
            pts = {n: (p, 1.0) for n, p in zip(names, turned)}
            pose = ep.solve_pose(pts, template, ep.camera_matrix(tw, th, 3.0))
            back = ep.pose_back(pose, turn)
            got = (back["yaw"], back["pitch"], back["roll"])
            np.testing.assert_allclose(got, known, atol=1.0, err_msg=f"turn {turn}")
            # The mapped rvec/tvec reproject onto the original picture.
            proj = cv2.projectPoints(obj, back["rvec"], back["tvec"], K, None)[0][:, 0]
            np.testing.assert_allclose(proj, uv, atol=0.5, err_msg=f"turn {turn}")

    def test_pose_back_wraps_roll(self):
        for turn in TURNS:
            back = ep.pose_back({"yaw": 0., "pitch": 0., "roll": 170.}, turn)
            self.assertTrue(-180 <= back["roll"] <= 180)
            self.assertAlmostEqual((back["roll"] - (170 - turn) + 180) % 360 - 180, 0, places=6)


class FakeDetector:
    """Returns fixed faces per turn; the turn is read from a marker pixel in the top-left corner."""

    def __init__(self, w, h, faces):
        self.w, self.h, self.faces = w, h, faces
        self.calls = 0

    def __call__(self, img):
        self.calls += 1
        corners = {0: img[0, 0], 90: img[0, -1], 180: img[-1, -1], 270: img[-1, 0]}
        turn = next(t for t, px in corners.items() if px[2] == 255)
        out = []
        for box, score, kps in self.faces.get(turn, []):
            out.append({"bbox": np.array([*turn_box(box, turn, self.w, self.h), score]),
                        "keypoints": kps})
        return out


class DetectFacesTest(unittest.TestCase):

    def setUp(self):
        self.w, self.h = 300, 200
        self.img = np.zeros((self.h, self.w, 3), np.uint8)
        self.img[0, 0] = (0, 0, 255)
        kps = lambda v: np.full((28, 3), float(v))  # noqa: E731
        a, b, c = (50, 50, 100, 100), (150, 40, 200, 90), (200, 120, 260, 180)
        self.faces = {
            0: [(a, .8, kps(1)), (b, .5, kps(2)), ((10, 150, 40, 190), .2, kps(9))],
            180: [(a, .9, kps(3))],              # loses: not 0.2 above the upright 0.8
            90: [(b, .95, kps(4)), (c, .85, kps(5))],
            270: [(c, .9, kps(6))],              # turned-only; beats the 90 reading of the same face
        }

    def test_detect_faces_merge(self):
        det = FakeDetector(self.w, self.h, self.faces)
        faces = ep.detect_faces(det, self.img, turns=True, min_score=.5)
        self.assertEqual(det.calls, 4)
        self.assertEqual([f["turn"] for f in faces], [0, 90, 270])
        self.assertEqual([round(float(f["bbox"][4]), 2) for f in faces], [.8, .95, .9])
        np.testing.assert_allclose(faces[0]["bbox"][:4], (50, 50, 100, 100))
        np.testing.assert_allclose(faces[1]["bbox"][:4], (150, 40, 200, 90))
        np.testing.assert_allclose(faces[2]["bbox"][:4], (200, 120, 260, 180))
        # Keypoints stay in the picture the face was found in.
        self.assertEqual([f["keypoints"][0, 0] for f in faces], [1, 4, 6])
        self.assertIs(faces[0]["view"], self.img)
        self.assertEqual(faces[1]["view"].shape[:2], (self.w, self.h))
        np.testing.assert_array_equal(faces[1]["view"], ep.turn_image(self.img, 90))
        np.testing.assert_array_equal(faces[2]["view"], ep.turn_image(self.img, 270))

    def test_detect_faces_without_turns(self):
        det = FakeDetector(self.w, self.h, self.faces)
        faces = ep.detect_faces(det, self.img, turns=False, min_score=.5)
        self.assertEqual(det.calls, 1)
        want = [f for f in FakeDetector(self.w, self.h, self.faces)(self.img) if f["bbox"][4] >= .5]
        self.assertEqual(len(faces), len(want))
        for f, g in zip(faces, want):
            np.testing.assert_array_equal(f["bbox"], g["bbox"])
            np.testing.assert_array_equal(f["keypoints"], g["keypoints"])
            self.assertEqual(f["turn"], 0)

    def test_turned_winner_over_weak_upright_is_appended(self):
        # The beaten upright reading is below min_score, so it had no index: append the turned face.
        faces = {0: [((10, 10, 60, 60), .3, np.zeros((28, 3)))],
                 180: [((10, 10, 60, 60), .9, np.zeros((28, 3)))]}
        out = ep.detect_faces(FakeDetector(self.w, self.h, faces), self.img, turns=True, min_score=.5)
        self.assertEqual([f["turn"] for f in out], [180])

    def test_margin_uses_unfiltered_upright_score(self):
        faces = {0: [((10, 10, 60, 60), .45, np.zeros((28, 3)))],
                 90: [((10, 10, 60, 60), .6, np.zeros((28, 3)))]}
        out = ep.detect_faces(FakeDetector(self.w, self.h, faces), self.img, turns=True, min_score=.5)
        self.assertEqual(out, [])


class TurnColumnTest(unittest.TestCase):

    def _run_main(self, out, *flags):
        tmp = Path(self._tmp.name)
        argv = ["estimate_pose", str(tmp / "in"), "-o", str(out), "--no-overlays", "--device", "cpu", *flags]
        with mock.patch.object(sys, "argv", argv), redirect_stdout(io.TextIOWrapper(io.BytesIO())):
            ep.main()

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        tmp = Path(self._tmp.name)
        (tmp / "in").mkdir()
        ep.write_image(tmp / "in" / "a.png", np.zeros((8, 8, 3), np.uint8))

    def _write_results(self, out, fields):
        out.mkdir()
        with open(out / "results.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writeheader()
            w.writerow({k: "" for k in fields} | {"image": "old.png", "face": 0})

    def test_append_without_turn_column(self):
        out = Path(self._tmp.name) / "out"
        self._write_results(out, ep.RESULT_FIELDS)
        before = (out / "results.csv").read_bytes()
        with self.assertRaises(SystemExit) as cm:
            self._run_main(out, "--turns")
        self.assertIn("results.csv", str(cm.exception))
        self.assertIn("turn", str(cm.exception))
        self.assertEqual((out / "results.csv").read_bytes(), before)

    def test_append_turn_column_without_flag(self):
        out = Path(self._tmp.name) / "out"
        self._write_results(out, ep.RESULT_FIELDS + ["turn"])
        before = (out / "results.csv").read_bytes()
        with self.assertRaises(SystemExit) as cm:
            self._run_main(out)
        self.assertIn("results.csv", str(cm.exception))
        self.assertEqual((out / "results.csv").read_bytes(), before)


class AnalyzeTest(unittest.TestCase):
    """_analyze with a fake detector: a turned face is solved turned and reported in the original picture."""

    def _rows(self, faces, turns):
        w = h = 400
        img = np.zeros((h, w, 3), np.uint8)
        img[0, 0] = (0, 0, 255)
        opts = {"turns": turns, "adaptive": False, "robust": False, "weighted": False, "min_face_score": .5,
                "min_score": .3, "focal_scale": 3.0, "show_indices": False, "overlay_dir": None}
        with mock.patch.dict(ep._WORKER, detector=FakeDetector(w, h, faces), template=ep.DEFAULT_TEMPLATE,
                             opts=opts):
            return ep._analyze(("x.png", "x.png"), img)[1]

    def _face(self, yaw, pitch, roll, turn, score):
        """Keypoints of a head at (yaw, pitch, roll) in the original 400x400 picture, as seen at `turn`."""
        from tests.test_synthetic import fake_head_points, project
        K = ep.camera_matrix(400, 400, 3.0)
        kps = project(fake_head_points(), yaw, pitch, roll, K)
        box = (*kps[:, :2].min(0), *kps[:, :2].max(0))
        seen = np.c_[turn_points(kps[:, :2], turn, 400, 400), kps[:, 2]]
        return box, score, seen

    def test_upside_down_face(self):
        box, score, seen = self._face(20, 5, 175, 180, .95)
        rows = self._rows({180: [(box, score, seen)]}, turns=True)
        self.assertEqual(len(rows), 1)
        r = rows[0]
        self.assertEqual(r["turn"], 180)
        np.testing.assert_allclose([r["yaw"], r["pitch"], r["roll"]], [20, 5, 175], atol=2)
        self.assertAlmostEqual((r["heur_roll"] - 175 + 180) % 360 - 180, 0, delta=5)
        np.testing.assert_allclose([float(v) for v in r["bbox"].split()], box, atol=1)
        self.assertEqual(self._rows({180: [(box, score, seen)]}, turns=False), [])

    def test_sideways_face(self):
        box, score, seen = self._face(-15, 10, -95, 90, .9)
        r = self._rows({90: [(box, score, seen)]}, turns=True)[0]
        self.assertEqual(r["turn"], 90)
        np.testing.assert_allclose([r["yaw"], r["pitch"], r["roll"]], [-15, 10, -95], atol=2)
        self.assertEqual(r["heur_yaw"], "")

    def test_upright_rows_unchanged_by_turns(self):
        up = self._face(10, 0, 5, 0, .9)
        down = self._face(10, 0, 5, 180, .6)   # the same head read weakly upside down: upright keeps it
        faces = {0: [up], 180: [down]}
        plain = self._rows(faces, turns=False)
        turned = self._rows(faces, turns=True)
        self.assertEqual([r.pop("turn") for r in turned], [0])
        self.assertEqual(plain, turned)


if __name__ == "__main__":
    unittest.main()

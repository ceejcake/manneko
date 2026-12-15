"""Turned faces in estimate_pose: picture turns, mapping back, and the merge of turned detections."""

import csv
import io
import json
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
        faces = {0: [((10, 10, 60, 60), .3, confident_kps())],
                 180: [((10, 10, 60, 60), .9, confident_kps())]}
        out = ep.detect_faces(FakeDetector(self.w, self.h, faces), self.img, turns=True, min_score=.5)
        self.assertEqual([f["turn"] for f in out], [180])

    def test_margin_uses_unfiltered_upright_score(self):
        # Upright .65 is below min_score .7 but still the rival: the turned .82 is not .2 above it.
        faces = {0: [((10, 10, 60, 60), .65, confident_kps())],
                 90: [((10, 10, 60, 60), .82, confident_kps())]}
        out = ep.detect_faces(FakeDetector(self.w, self.h, faces), self.img, turns=True, min_score=.7)
        self.assertEqual(out, [])


def confident_kps(score=.9):
    """28 keypoints that semantic_points turns into 7 named points (all at one spot, so no eye corners)."""
    return np.full((28, 3), float(score))


def few_kps():
    """Only the nose and the chin are confident: 2 named points."""
    kps = np.zeros((28, 3))
    kps[[ep.NOSE, ep.CHIN], 2] = .9
    return kps


class TurnFloorTest(unittest.TestCase):
    """A turned reading takes part only with det score >= TURN_MIN_SCORE and
    >= TURN_MIN_POINTS confident named landmarks in its turned view."""

    def setUp(self):
        self.w, self.h = 300, 200
        self.img = np.zeros((self.h, self.w, 3), np.uint8)
        self.img[0, 0] = (0, 0, 255)
        self.a, self.b = (50, 50, 100, 100), (180, 100, 240, 160)

    def _run(self, faces, **kw):
        return ep.detect_faces(FakeDetector(self.w, self.h, faces), self.img, turns=True, min_score=.5, **kw)

    def test_constants(self):
        self.assertEqual(ep.TURN_MIN_SCORE, .8)
        self.assertEqual(ep.TURN_MIN_POINTS, 5)
        self.assertEqual(len(ep.semantic_points(confident_kps(), .3)), 7)
        self.assertEqual(len(ep.semantic_points(few_kps(), .3)), 2)

    def test_few_landmarks_neither_replaces_nor_appends(self):
        faces = {0: [(self.a, .6, confident_kps())],
                 180: [(self.a, .95, few_kps())],       # would beat the upright .6
                 90: [(self.b, .95, few_kps())]}        # turned only
        out = self._run(faces)
        self.assertEqual([f["turn"] for f in out], [0])
        self.assertAlmostEqual(float(out[0]["bbox"][4]), .6)

    def test_low_score_is_dropped(self):
        faces = {0: [(self.a, .5, confident_kps())],
                 180: [(self.a, .75, confident_kps())],  # .2 above the upright, but under the floor
                 270: [(self.b, .75, confident_kps())]}
        out = self._run(faces)
        self.assertEqual([f["turn"] for f in out], [0])
        self.assertAlmostEqual(float(out[0]["bbox"][4]), .5)

    def test_confident_turned_faces_still_count(self):
        faces = {0: [(self.a, .6, confident_kps())],
                 180: [(self.a, .9, confident_kps())],
                 90: [(self.b, .9, confident_kps())]}
        out = self._run(faces)
        self.assertEqual([f["turn"] for f in out], [180, 90])

    def test_junk_reading_does_not_hide_a_good_one(self):
        # The same head at two turns: the junk (few landmarks) scores higher, the real one must survive.
        faces = {90: [(self.b, .97, few_kps())], 270: [(self.b, .9, confident_kps())]}
        self.assertEqual([f["turn"] for f in self._run(faces)], [270])

    def test_landmark_min_score_is_used(self):
        faces = {180: [(self.a, .9, confident_kps(.5))]}
        self.assertEqual([f["turn"] for f in self._run(faces)], [180])
        self.assertEqual(self._run(faces, landmark_min_score=.6), [])

    def test_upright_faces_are_not_floored(self):
        faces = {0: [(self.a, .55, few_kps())]}
        self.assertEqual([f["turn"] for f in self._run(faces)], [0])

    def test_analyze_passes_landmark_min_score(self):
        w = h = 400
        img = np.zeros((h, w, 3), np.uint8)
        img[0, 0] = (0, 0, 255)
        faces = {180: [((50, 50, 150, 150), .9, confident_kps(.5))]}
        opts = {"turns": True, "adaptive": False, "robust": False, "weighted": False, "min_face_score": .5,
                "min_score": .6, "focal_scale": 3.0, "show_indices": False, "overlay_dir": None}
        with mock.patch.dict(ep._WORKER, detector=FakeDetector(w, h, faces), template=ep.DEFAULT_TEMPLATE,
                             opts=opts):
            self.assertEqual(ep._analyze(("x.png", "x.png"), img)[1], [])

    def test_app_passes_landmark_min_score(self):
        from manneko import app
        img = np.zeros((400, 400, 3), np.uint8)
        img[0, 0] = (0, 0, 255)
        faces = {180: [((50, 50, 150, 150), .9, confident_kps(.5))]}
        service = app.PoseService(FakeDetector(400, 400, faces), dict(ep.DEFAULT_TEMPLATE), .6, .5, 3.0, turns=True)
        res = service.analyze(cv2.imencode(".png", img)[1].tobytes(), "x.png")
        self.assertEqual(res["faces"], [])


class FuseWrapTest(unittest.TestCase):

    @staticmethod
    def _solver(roll):
        from manneko.pose import pose_fusion as pf
        return {"yaw": "0", "pitch": str(pf.PITCH_BIAS), "roll": str(roll), "n_points": "11", "rel_error": "0.02",
                "ambiguous": "False", "heur_yaw": "", "det_score": "0.99"}

    def test_roll_across_180(self):
        from manneko.pose import pose_fusion as pf
        for s, n in ((179, -179), (-179, 179), (179.8, -177), (-179.8, 177)):
            f = pf.fuse(self._solver(s), (0., 0., n), 0.)
            self.assertEqual(f["source"], "both")
            self.assertTrue(-180 <= f["roll"] <= 180, f"{s}, {n}: {f['roll']}")
            self.assertGreater(abs(f["roll"]), 178, f"{s}, {n}: {f['roll']}")

    def test_in_range_blend_unchanged(self):
        from manneko.pose import pose_fusion as pf
        f = pf.fuse(self._solver(10), (4., 2., 14.), 0.)
        self.assertAlmostEqual(f["roll"], 10 + .2 * 4)
        self.assertAlmostEqual(f["yaw"], 2.)


class FusePoseTurnTest(unittest.TestCase):

    def _run(self, with_turn):
        from manneko.pose import fuse_pose
        with tempfile.TemporaryDirectory() as folder:
            tmp = Path(folder)
            fields = ep.RESULT_FIELDS + (["turn"] if with_turn else [])
            rows = []
            for face, turn in ((0, 0), (1, 180)):
                row = {k: "" for k in fields}
                row.update(image="1.jpg", face=str(face), bbox=f"{face} 0 10 10", yaw="10", pitch="0", roll="0",
                           n_points="11", rel_error="0.02", det_score="0.99", ambiguous="False")
                if with_turn:
                    row["turn"] = str(turn)
                rows.append(row)
            write_csv(tmp / "pose_fitted/results.csv", rows, fields)
            (tmp / "pose_net").mkdir()
            np.savez(tmp / "pose_net/library.npz", image=np.array(["1.jpg"]), face=np.array(["0"]),
                     bbox=np.array(["0 0 10 10"]), angles=np.array([[12, 0, 0]], np.float32),
                     flip_gap=np.array([1.0], np.float32))
            with redirect_stdout(io.StringIO()):
                fuse_pose.main(["--data", str(tmp)])
            with open(tmp / "pose_v2/results.csv", encoding="utf8") as fh:
                reader = csv.DictReader(fh)
                return reader.fieldnames, list(reader)

    def test_turn_carried(self):
        from manneko.pose import fuse_pose
        fields, rows = self._run(True)
        self.assertEqual(fields, ep.RESULT_FIELDS + ["turn"] + fuse_pose.EXTRA)
        self.assertEqual([r["turn"] for r in rows], ["0", "180"])

    def test_without_turn_unchanged(self):
        from manneko.pose import fuse_pose
        fields, rows = self._run(False)
        self.assertEqual(fields, ep.RESULT_FIELDS + fuse_pose.EXTRA)
        self.assertEqual(len(rows), 2)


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


# ---------------------------------------------------------------------------
# Task 3: the turn through crops, the network, and the app
# ---------------------------------------------------------------------------

def write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


class IndexTurnTest(unittest.TestCase):

    def _index(self, fitted, plain=None):
        import argparse
        from manneko.pose import pose_data
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp)
            (data / "images").mkdir()
            for name in ("a.png", "b.png"):
                cv2.imwrite(str(data / "images" / name), np.full((120, 160, 3), 90, np.uint8))
            fields = ["image", "face", "bbox"] + (["turn"] if "turn" in fitted[0] else [])
            write_csv(data / "pose_fitted/results.csv", fitted, fields)
            if plain is not None:
                write_csv(data / "pose/results.csv", plain, list(plain[0]))
            with redirect_stdout(io.StringIO()):
                pose_data.do_real(argparse.Namespace(data=data))
            with np.load(data / "crops/real_index.npz") as z:
                return {k: z[k] for k in z.files}

    def test_index_turn(self):
        fitted = [{"image": "a.png", "face": 0, "bbox": "10 10 50 50", "turn": 0},
                  {"image": "a.png", "face": 1, "bbox": "60 20 100 60", "turn": 180},
                  {"image": "b.png", "face": 0, "bbox": "20 20 70 70", "turn": ""},
                  {"image": "b.png", "face": 1, "bbox": "80 30 120 70", "turn": 270}]
        # pose/results.csv: one face only there (turn 90), one disagreeing with pose_fitted (fitted wins).
        plain = [{"image": "b.png", "face": 1, "bbox": "80 30 120 70", "turn": 90},
                 {"image": "b.png", "face": 2, "bbox": "5 60 35 90", "turn": 90}]
        z = self._index(fitted, plain)
        self.assertEqual(list(z["image"]), ["a.png", "a.png", "b.png", "b.png", "b.png"])
        self.assertEqual(z["turn"].tolist(), [0, 180, 0, 270, 90])
        self.assertTrue(np.issubdtype(z["turn"].dtype, np.integer))

    def test_index_without_turn_column(self):
        fitted = [{"image": "a.png", "face": 0, "bbox": "10 10 50 50"},
                  {"image": "b.png", "face": 0, "bbox": "20 20 70 70"}]
        z = self._index(fitted)
        self.assertEqual(z["turn"].tolist(), [0, 0])
        self.assertTrue(z["ok"].all())


class IdentityModel:
    """A stub network: every view gets the identity rotation."""

    def eval(self):
        return self

    def __call__(self, v):
        import torch
        return torch.eye(3).expand(len(v), 3, 3).clone()


class MarkerModel:
    """A stub network that reads the head's roll from a white dot that sits above the face centre
    when the head is upright: roll = how far the dot is turned clockwise on screen. Records what it saw."""

    def __init__(self):
        self.seen = []

    def eval(self):
        return self

    def __call__(self, v):
        import torch
        from manneko.pose import pose_net as pn
        mask = (v[:, 0] > 0.5).float()                     # normalised: white = 1, grey ~ 0
        n, hgt, wid = mask.shape
        ys = torch.arange(hgt, dtype=torch.float32).view(1, -1, 1) - (hgt - 1) / 2
        xs = torch.arange(wid, dtype=torch.float32).view(1, 1, -1) - (wid - 1) / 2
        total = mask.sum((1, 2)).clamp(min=1)
        dx, dy = (mask * xs).sum((1, 2)) / total, (mask * ys).sum((1, 2)) / total
        roll = torch.atan2(dx, -dy)
        self.seen.append(torch.rad2deg(roll))
        return pn.roll_matrix(roll)


def wrap(a):
    return (np.asarray(a) + 180) % 360 - 180


class PredictTurnTest(unittest.TestCase):

    def test_predict_turn_seed(self):
        from manneko.pose import pose_net as pn
        crops = np.full((3, 256, 256, 3), 127, np.uint8)
        plain_r, plain_g = pn.predict(IdentityModel(), crops, "cpu")
        none_r, none_g = pn.predict(IdentityModel(), crops, "cpu", turn_deg=None)
        zero_r, zero_g = pn.predict(IdentityModel(), crops, "cpu", turn_deg=np.zeros(3, int))
        for r, g in ((none_r, none_g), (zero_r, zero_g)):
            np.testing.assert_array_equal(r, plain_r)
            np.testing.assert_array_equal(g, plain_g)
        r, _ = pn.predict(IdentityModel(), crops, "cpu", turn_deg=np.array([180, 0, 90]))
        ang = pn.matrix_to_angles_np(r)
        self.assertAlmostEqual(abs(ang[0, 2]), 180, delta=1e-3)
        np.testing.assert_allclose(ang[1], [0, 0, 0], atol=1e-4)
        self.assertAlmostEqual(ang[2, 2], -90, delta=1e-3)   # roll = -turn, as estimate_pose's pose_back

    def test_turned_crop_is_seen_upright(self):
        """A crop physically turned with cv2.rotate, predicted with the turn estimate_pose would report
        for it: the network's first look is upright and the result is the head's roll in the picture."""
        from manneko.pose import pose_net as pn
        upright = np.full((256, 256, 3), 127, np.uint8)
        cv2.circle(upright, (128, 78), 12, (255, 255, 255), -1)   # dot above the centre
        undo = {0: None, 90: cv2.ROTATE_90_COUNTERCLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_CLOCKWISE}
        for turn, code in undo.items():
            picture = upright if code is None else cv2.rotate(upright, code)
            # estimate_pose finds this head at `turn`: the picture turned by it is upright.
            np.testing.assert_array_equal(ep.turn_image(picture, turn), upright)
            model = MarkerModel()
            r, _ = pn.predict(model, picture[None], "cpu", turn_deg=np.array([turn]))
            self.assertLess(abs(float(model.seen[0][0])), 2, f"turn {turn}: first look not upright")
            roll = pn.matrix_to_angles_np(r)[0, 2]
            self.assertAlmostEqual(float(wrap(roll + turn)), 0, delta=2, msg=f"turn {turn}")
            # The same as finding the tilt without the hint.
            r0, _ = pn.predict(MarkerModel(), picture[None], "cpu")
            self.assertAlmostEqual(float(wrap(pn.matrix_to_angles_np(r0)[0, 2] - roll)), 0, delta=2)


class AppTurnsTest(unittest.TestCase):
    """PoseService.analyze with --turns: a turned face comes back in the original picture."""

    W = H = 400

    def _analyze(self, faces, turns):
        from manneko import app
        img = np.zeros((self.H, self.W, 3), np.uint8)
        img[0, 0] = (0, 0, 255)
        det = FakeDetector(self.W, self.H, faces)
        service = app.PoseService(det, dict(ep.DEFAULT_TEMPLATE), .3, .5, 3.0, turns=turns)
        return service.analyze(cv2.imencode(".png", img)[1].tobytes(), "x.png")

    def test_turned_face_lines_up(self):
        box, score, seen = AnalyzeTest._face(None, 20, 5, 175, 180, .95)
        res = self._analyze({180: [(box, score, seen)]}, turns=True)
        self.assertEqual(len(res["faces"]), 1)
        f = res["faces"][0]
        self.assertEqual(f["turn"], 180)
        np.testing.assert_allclose(f["bbox"], box, atol=1e-6)
        kps = np.array(f["keypoints"])
        # 180 is its own inverse, so the test's own helper maps the turned points back.
        original = np.c_[turn_points(seen[:, :2], 180, self.W, self.H), seen[:, 2]]
        np.testing.assert_allclose(kps, original, atol=1e-6)
        self.assertTrue((kps[:, 0] >= box[0] - 1).all() and (kps[:, 0] <= box[2] + 1).all())
        p = f["pose"]
        np.testing.assert_allclose([p["yaw"], p["pitch"], p["roll"]], [20, 5, 175], atol=2)
        self.assertAlmostEqual(float(wrap(f["heuristic"]["roll"] - 175)), 0, delta=5)
        # The sphere: R, t with the response's K put the template points onto the returned points.
        K = np.array(res["K"])
        names = list(f["points"])
        obj = np.array([res["template"][n] for n in names], float)
        proj = cv2.projectPoints(obj, cv2.Rodrigues(np.array(p["R"]))[0], np.array(p["t"]), K, None)[0][:, 0]
        pts = np.array([f["points"][n] for n in names])
        self.assertLess(np.median(np.linalg.norm(proj - pts, axis=1)), 3)
        # Without --turns the upside-down face is not found, as before.
        self.assertEqual(self._analyze({180: [(box, score, seen)]}, turns=False)["faces"], [])

    def test_upright_response_unchanged_by_turns(self):
        up = AnalyzeTest._face(None, 10, 0, 5, 0, .9)
        plain = self._analyze({0: [up]}, turns=False)
        turned = self._analyze({0: [up]}, turns=True)
        self.assertNotIn("turn", plain["faces"][0])
        self.assertEqual([f.pop("turn") for f in turned["faces"]], [0])
        self.assertEqual(json.dumps(plain, sort_keys=True), json.dumps(turned, sort_keys=True))


class MeasureTurnsTest(unittest.TestCase):

    def test_measure_passes_turns(self):
        from manneko.pipeline import hq
        calls = []
        with mock.patch.object(hq, "_run_step", lambda name, args: calls.append((name, [str(a) for a in args]))), \
                mock.patch.object(hq, "_select", lambda *a: None), redirect_stdout(io.StringIO()):
            hq.measure(Path(tempfile.gettempdir()) / "nope", "pose_net_hq")
        est = [a for name, a in calls if name.startswith("estimate_pose")]
        self.assertEqual(len(est), 2)
        for a in est:
            self.assertIn("--turns", a)


if __name__ == "__main__":
    unittest.main()

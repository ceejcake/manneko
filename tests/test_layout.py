import contextlib
import csv
import io
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

from manneko.pipeline import layout
from manneko.pipeline.layout import excluded_ids, gutter_lines, is_excluded

COLOURS = [(200, 60, 40), (40, 160, 90), (60, 80, 210), (190, 170, 30), (120, 40, 150), (30, 150, 170)]


def textured(h, w, colour, rng):
    tile = np.empty((h, w, 3), np.float32)
    tile[:] = colour
    tile += rng.normal(0, 30, (h, w, 1))
    return np.clip(tile, 0, 255).astype(np.uint8)


def strips(rng, w=600, h=900, n=4, gap=8):
    img = np.full((h, w, 3), 255, np.uint8)
    sw = (w - (n - 1) * gap) // n
    for i in range(n):
        x = i * (sw + gap)
        img[:, x:x + sw] = textured(h, sw, COLOURS[i], rng)
    return img


def grid(rng, w=900, h=600, rows=2, cols=3, gap=8):
    img = np.full((h, w, 3), 255, np.uint8)
    th, tw = (h - (rows - 1) * gap) // rows, (w - (cols - 1) * gap) // cols
    for r in range(rows):
        for c in range(cols):
            y, x = r * (th + gap), c * (tw + gap)
            img[y:y + th, x:x + tw] = textured(th, tw, COLOURS[r * cols + c], rng)
    return img


def illustration(rng, w=800, h=1000):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img = np.stack([120 + 80 * yy / h, 90 + 100 * xx / w, 200 - 60 * (xx + yy) / (w + h)], -1)
    img = img.astype(np.uint8)
    for _ in range(25):
        centre = (int(rng.integers(0, w)), int(rng.integers(0, h)))
        colour = tuple(int(v) for v in rng.integers(0, 256, 3))
        cv2.circle(img, centre, int(rng.integers(20, 150)), colour, -1)
    # one straight edge that does not span the picture
    cv2.rectangle(img, (int(w * 0.1), h // 2), (int(w * 0.6), h - 1), (30, 30, 30), -1)
    return cv2.GaussianBlur(img, (5, 5), 0)


def subject_on_white(rng, w=1000, h=800):
    """Flat white background, textured figures in the middle with narrow white gaps
    between them: flat columns inside a flat background, not gutters."""
    img = np.full((h, w, 3), 255, np.uint8)
    for k, cx in enumerate((300, 520, 740)):
        mask = np.zeros((h, w), np.uint8)
        cv2.ellipse(mask, (cx, h // 2), (100, 250), 0, 0, 360, 255, -1)
        img[mask > 0] = textured(h, w, COLOURS[k], rng)[mask > 0]
    return img


def panels(rng, axis, w=1000, h=800, gap=10, margin=20):
    """Two textured panels side by side (axis 1) or stacked (axis 0) on white."""
    img = np.full((h, w, 3), 255, np.uint8)
    if axis == 1:
        pw = (w - 2 * margin - gap) // 2
        img[margin:h - margin, margin:margin + pw] = textured(h - 2 * margin, pw, COLOURS[0], rng)
        img[margin:h - margin, margin + pw + gap:margin + 2 * pw + gap] = textured(h - 2 * margin, pw, COLOURS[1], rng)
    else:
        ph = (h - 2 * margin - gap) // 2
        img[margin:margin + ph, margin:w - margin] = textured(ph, w - 2 * margin, COLOURS[0], rng)
        img[margin + ph + gap:margin + 2 * ph + gap, margin:w - margin] = textured(ph, w - 2 * margin, COLOURS[1], rng)
    return img


def write_layout(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=layout.COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in layout.COLUMNS})


class GutterTest(unittest.TestCase):
    def test_gutters_strips(self):
        img = strips(np.random.default_rng(0))
        self.assertGreaterEqual(gutter_lines(img)[0], 3)

    def test_gutters_grid(self):
        counts = gutter_lines(grid(np.random.default_rng(1)))
        self.assertGreaterEqual(counts[0], 1)
        self.assertGreaterEqual(counts[1], 1)
        self.assertNotEqual(is_excluded({}, counts), "")

    def test_gutters_plain(self):
        img = illustration(np.random.default_rng(2))
        self.assertEqual(is_excluded({}, gutter_lines(img)), "")

    def test_margins_are_not_gutters(self):
        # a picture framed by a white margin and a black frame line is still one picture
        inner = illustration(np.random.default_rng(3), 600, 800)
        img = np.full((1000, 800, 3), 255, np.uint8)
        img[95:905, 95:705] = 0
        img[100:900, 100:700] = inner
        self.assertEqual(gutter_lines(img), (0, 0))

    def test_flat_background_is_not_gutters(self):
        # flat columns between figures on a white background have content on one side
        # at a time along most of their length: they do not part two panels
        img = subject_on_white(np.random.default_rng(4))
        self.assertEqual(is_excluded({}, gutter_lines(img), layout.gutter_counts(img)[2]), "")

    def test_two_panels_split(self):
        img = panels(np.random.default_rng(5), axis=1)
        v, h, split = layout.gutter_counts(img)
        self.assertEqual((v, h, split), (1, 0, True))
        self.assertNotEqual(is_excluded({}, (v, h), split), "")
        # a lone horizontal line is more often a horizon than a panel border: kept
        v, h, split = layout.gutter_counts(panels(np.random.default_rng(6), axis=0))
        self.assertEqual((v, h, split), (0, 1, False))
        self.assertEqual(is_excluded({}, (v, h), split), "")

    def test_photo_rule(self):
        self.assertEqual(is_excluded({"realistic": 0.87}, (0, 0)), "photo (realistic 0.87)")
        self.assertEqual(is_excluded({"realistic": 0.29}, (0, 0)), "")
        self.assertEqual(is_excluded({"comic": 0.9, "realistic": 0.9}, (0, 0)), "comic 0.90")
        self.assertIn("realistic", layout.COLUMNS)

    def test_tag_threshold(self):
        self.assertNotEqual(is_excluded({"comic": 0.36}, (0, 0)), "")
        self.assertEqual(is_excluded({"comic": 0.34, "upside-down": 0.9}, (0, 0)), "")
        self.assertEqual(is_excluded({}, (1, 0)), "")
        self.assertNotEqual(is_excluded({}, (2, 0)), "")
        self.assertNotEqual(is_excluded({}, (1, 0), split=True), "")


class ExcludedIdsTest(unittest.TestCase):
    def test_excluded_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp)
            self.assertEqual(excluded_ids(data), set())
            write_layout(data / "layout.csv", [{"id": 11, "comic": 0.8, "excluded": "comic 0.80"},
                                               {"id": 12, "comic": 0.1, "excluded": ""}])
            self.assertEqual(excluded_ids(data), {11})


class FakeTagger:
    def __init__(self, scores):
        self.scores = scores

    def __call__(self, images):
        return [dict(self.scores) for _ in images]


class TagLibraryTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.data = Path(self._tmp.name)
        (self.data / "images").mkdir()

    def _img(self, stem, img):
        ok, buf = cv2.imencode(".jpg", img)
        buf.tofile(str(self.data / "images" / f"{stem}.jpg"))

    def test_missing_model(self):
        self._img(1, illustration(np.random.default_rng(0), 200, 260))
        with mock.patch.object(layout, "MODEL_DIR", self.data / "nope"), \
                contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(SystemExit) as cm:
                layout.tag_library(self.data)
        self.assertIn("tagger model missing", str(cm.exception))
        self.assertFalse((self.data / "layout.csv").exists())

    def test_appends_new_ids(self):
        rng = np.random.default_rng(0)
        self._img(1, illustration(rng, 300, 400))
        self._img(2, grid(rng, 450, 300))
        write_layout(self.data / "layout.csv", [{"id": 3, "excluded": "comic 0.90"}])
        self._img(3, illustration(rng, 300, 400))
        tagger = FakeTagger({t: 0.1 for t in layout.TAGS})
        with mock.patch.object(layout, "Tagger", return_value=tagger), \
                contextlib.redirect_stdout(io.StringIO()):
            counts = layout.tag_library(self.data, batch=1)
        self.assertEqual(counts["tagged"], 2)
        self.assertEqual(counts["excluded"], 1)
        self.assertEqual(counts["skipped"], 1)
        with open(self.data / "layout.csv", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        self.assertEqual([r["id"] for r in rows], ["3", "1", "2"])
        self.assertEqual(list(rows[0]), layout.COLUMNS)
        self.assertEqual(excluded_ids(self.data), {2, 3})
        with mock.patch.object(layout, "Tagger") as again, contextlib.redirect_stdout(io.StringIO()):
            counts = layout.tag_library(self.data)
        again.assert_not_called()
        self.assertEqual(counts["tagged"], 0)


    def test_redo_rewrites_atomically(self):
        rng = np.random.default_rng(1)
        self._img(1, illustration(rng, 300, 400))
        self._img(2, grid(rng, 450, 300))
        write_layout(self.data / "layout.csv", [{"id": 2, "excluded": ""}, {"id": 9, "excluded": "comic 0.90"}])
        before = (self.data / "layout.csv").read_bytes()
        with mock.patch.object(layout, "MODEL_DIR", self.data / "nope"), \
                contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit):
            layout.tag_library(self.data, redo=True)
        self.assertEqual((self.data / "layout.csv").read_bytes(), before)
        tagger = FakeTagger({t: 0.1 for t in layout.TAGS})
        with mock.patch.object(layout, "Tagger", return_value=tagger), \
                contextlib.redirect_stdout(io.StringIO()):
            counts = layout.tag_library(self.data, batch=1, redo=True)
        self.assertEqual((counts["tagged"], counts["skipped"]), (2, 0))
        with open(self.data / "layout.csv", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        self.assertEqual([r["id"] for r in rows], ["1", "2"])
        self.assertEqual(excluded_ids(self.data), {2})
        self.assertEqual(sorted(p.name for p in self.data.iterdir()), ["images", "layout.csv"])

    def test_hq_tag_redo_flag(self):
        from manneko.pipeline import hq
        counts = {"tagged": 0, "excluded": 0, "skipped": 0, "unreadable": 0}
        with mock.patch.object(layout, "tag_library", return_value=counts) as lib, \
                contextlib.redirect_stdout(io.StringIO()):
            hq.main(["tag", "--data", str(self.data), "--redo"])
            hq.main(["tag", "--data", str(self.data)])
        self.assertEqual([c.kwargs["redo"] for c in lib.call_args_list], [True, False])


class MeasureRunsTagFirstTest(unittest.TestCase):
    def test_measure_tags_first(self):
        from manneko.pipeline import hq
        steps = []
        with mock.patch.object(hq, "_run_step", side_effect=lambda name, *a, **k: steps.append(name)), \
                mock.patch.object(hq, "_select"), contextlib.redirect_stdout(io.StringIO()):
            hq.measure(Path("data_hq"), "pose_net")
        self.assertEqual(steps[0], "tag")


class GateTest(unittest.TestCase):
    """Excluded images leave the review queue, the reference browser and the pseudo pool."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.data = Path(self._tmp.name) / "data"
        (self.data / "images").mkdir(parents=True)
        (self.data / "pose").mkdir()
        for i in (101, 102):
            (self.data / "images" / f"{i}.jpg").write_bytes(b"x")
        cols = ["image", "face", "det_score", "bbox", "yaw", "pitch", "roll", "rel_error",
                "ambiguous", "heur_yaw", "n_points"]
        with open(self.data / "pose/results.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(cols)
            for i in (101, 102):
                w.writerow([f"{i}.jpg", 0, 0.95, "10 10 50 50", 5, 0, 0, 0.05, "False", 5, 11])
        with open(self.data / "final.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["id", "file", "face", "bbox", "yaw", "pitch", "roll", "fit_error"])
            for i in (101, 102):
                w.writerow([i, f"{i}.jpg", 0, "10 10 50 50", 5, 0, 0, 0.05])

    def test_app_skips_excluded(self):
        from manneko import app
        labels = Path(self._tmp.name) / "labels"
        queue = app.LabelQueue(self.data, labels, fitted=False)
        library = app.RefLibrary(self.data, fitted=False)
        self.assertEqual(sorted(queue._load()), ["101_0", "102_0"])
        self.assertEqual([r["id"] for r in library.refs()], [101, 102])
        write_layout(self.data / "layout.csv", [{"id": 102, "excluded": "gutters 2v 0h"},
                                                {"id": 101, "excluded": ""}])
        self.assertEqual(sorted(queue._load()), ["101_0"])
        self.assertEqual([r["id"] for r in library.refs()], [101])

    def test_pseudo_pool_blocks_excluded(self):
        from manneko.pose import pose_net as pn
        (self.data / "crops").mkdir()
        (self.data / "pose_fitted").mkdir()
        labels = Path(self._tmp.name) / "labels"
        labels.mkdir()
        (labels / "labels.jsonl").write_text("", encoding="utf-8")
        np.savez(self.data / "crops/real_index.npz", image=np.array(["101.jpg", "102.jpg"]),
                 face=np.array(["0", "0"]), bbox=np.array(["10 10 50 50"] * 2), ok=np.array([True, True]))
        np.save(self.data / "crops/real.npy", np.zeros((2, 4, 4, 3), np.uint8))
        (self.data / "pose_fitted/results.csv").write_text(
            "image,face,bbox,yaw,pitch,roll\n", encoding="utf-8")
        with mock.patch.object(pn, "DATA", self.data), mock.patch.object(pn, "LABELS", labels):
            self.assertEqual(pn.load_real()["blocked"].tolist(), [False, False])
            write_layout(self.data / "layout.csv", [{"id": 102, "excluded": "comic 0.50"}])
            self.assertEqual(pn.load_real()["blocked"].tolist(), [False, True])


if __name__ == "__main__":
    unittest.main()

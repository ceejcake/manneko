"""Keep / skip quality queue: predictions reach the browser, keep/skip ratings reach the model."""
import csv
import json
import os
import tempfile
import time
import unittest
from pathlib import Path

from manneko import app
from manneko.pipeline import quality_model as qm


class KeepSkipTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        root = Path(self._tmp.name)
        self.data, self.labels = root / "data", root / "labels"
        (self.data / "images").mkdir(parents=True)
        (self.data / "pose").mkdir()
        for i in (101, 102):
            (self.data / "images" / f"{i}.jpg").write_bytes(b"x")
        with open(self.data / "pose/results.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["image", "face", "det_score", "bbox", "yaw", "pitch", "roll", "rel_error",
                        "ambiguous", "heur_yaw", "n_points"])
            for i in (101, 102):
                w.writerow([f"{i}.jpg", 0, 0.95, "10 10 50 50", 5, 0, 0, 0.05, "False", 5, 11])
        with open(self.data / "final.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["id", "file", "face", "bbox", "yaw", "pitch", "roll", "fit_error"])
            for i in (101, 102):
                w.writerow([i, f"{i}.jpg", 0, "10 10 50 50", 5, 0, 0, 0.05])
        self.queue = app.LabelQueue(self.data, self.labels, fitted=False)

    def write_pred(self, value):
        path = self.data / "quality_pred.csv"
        path.write_text(f"file,face,bbox,overall\n101.jpg,0,10 10 50 50,{value}\n", encoding="utf-8")
        later = time.time() + 5   # a new mtime even on coarse file systems
        os.utime(path, (later, later))

    def test_refs_carry_prediction(self):
        refs = {r["key"]: r for r in self.queue.library.refs()}
        self.assertIsNone(refs["101_0"]["qp"])        # no model yet
        self.write_pred(0.48)
        refs = {r["key"]: r for r in self.queue.library.refs()}
        self.assertAlmostEqual(refs["101_0"]["qp"], 0.48)
        self.assertIsNone(refs["102_0"]["qp"])

    def test_nan_prediction_is_ignored(self):
        self.write_pred("nan")
        refs = {r["key"]: r for r in self.queue.library.refs()}
        self.assertIsNone(refs["101_0"]["qp"])
        json.dumps(refs, allow_nan=False)   # what /api/refs sends must stay valid JSON

    def test_keep_and_skip_save_as_good_and_poor(self):
        self.write_pred(0.5)
        self.queue.rate_quality({"key": "101_0", "rating": "good", "via": "keep"})
        self.queue.rate_quality({"key": "102_0", "rating": "poor", "via": "keep"})
        rows = [json.loads(l) for l in (self.labels / "quality.jsonl").read_text(encoding="utf8").splitlines()]
        self.assertEqual([(r["key"], r["rating"], r["via"]) for r in rows],
                         [("101_0", "good", "keep"), ("102_0", "poor", "keep")])
        self.assertEqual(rows[0]["predicted"], 0.5)
        self.assertEqual(self.queue.quality_ratings(), {"101_0": "good", "102_0": "poor"})
        with self.assertRaises(ValueError):
            self.queue.rate_quality({"key": "101_0", "rating": "good", "via": "other"})

    def test_quality_model_reads_keep_ratings_from_the_library(self):
        self.queue.rate_quality({"key": "101_0", "rating": "good", "via": "keep"})
        self.queue.rate_quality({"key": "102_0", "rating": "poor", "via": "keep"})
        old = (qm.DATA, qm.LABELS)
        self.addCleanup(qm.configure, *old)
        qm.configure(self.data, self.labels)
        self.assertEqual(qm.PRED, self.data / "quality_pred.csv")
        overall = qm.load_ratings()["overall"]
        self.assertEqual(overall[qm.box_key("101.jpg", "10 10 50 50")], 2)
        self.assertEqual(overall[qm.box_key("102.jpg", "10 10 50 50")], 0)


if __name__ == "__main__":
    unittest.main()

"""The training page on this PC: its queue, crops and saved answers (manneko/train_page.py)."""

import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

from manneko import app, train_page
from manneko.pose import estimate_pose as ep, repeats


def jpeg(shade):
    img = np.full((200, 300, 3), shade, np.uint8)
    return cv2.imencode(".jpg", img)[1].tobytes()


class TrainPageTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        root = Path(self._tmp.name)
        self.data, self.labels = root / "data", root / "labels"
        (self.data / "images").mkdir(parents=True)
        (self.data / "pose").mkdir()
        (self.labels / "images").mkdir(parents=True)
        self.pictures = {i: jpeg(40 * n) for n, i in enumerate((101, 102, 103), 1)}
        for i, data in self.pictures.items():
            (self.data / "images" / f"{i}.jpg").write_bytes(data)
        with open(self.data / "pose/results.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["image", "face", "det_score", "bbox", "yaw", "pitch", "roll", "rel_error",
                        "ambiguous", "heur_yaw", "n_points"])
            for i in self.pictures:
                w.writerow([f"{i}.jpg", 0, 0.95, "100 60 180 140", 25, -5, 40, 0.05, "False", 25, 11])
        with open(self.data / "final.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["id", "file", "face", "bbox", "yaw", "pitch", "roll", "fit_error"])
            for i in (101, 103):
                w.writerow([i, f"{i}.jpg", 0, "100 60 180 140", 25, -5, 40, 0.05])
        # 102 was labeled in the random queue: an evaluation face, so the one blind repeat.
        sha = hashlib.sha1(self.pictures[102]).hexdigest()
        (self.labels / "images" / f"{sha}.jpg").write_bytes(self.pictures[102])
        self.first = {"sha1": sha, "filename": "102.jpg", "image": f"images/{sha}.jpg", "face": 0,
                      "bbox": [100.0, 60.0, 180.0, 140.0], "predicted": {"yaw": 25.0, "pitch": -5.0, "roll": 40.0},
                      "label": {"yaw": 20.0, "pitch": -5.0, "roll": 40.0}, "human_confidence": None, "saved_ns": 1,
                      "source": {"key": "102_0", "id": 102, "face": 0, "mode": "random"}}
        (self.labels / "labels.jsonl").write_text(json.dumps(self.first) + "\n", encoding="utf-8")

        patch = mock.patch.object(app, "LABEL_DIR", self.labels)   # where save_label writes
        patch.start()
        self.addCleanup(patch.stop)
        self.queue = app.LabelQueue(self.data, self.labels, fitted=False)
        service = app.PoseService(None, dict(ep.DEFAULT_TEMPLATE), .3, .5, 3.0)   # no detector needed
        self.page = train_page.TrainPage(service, self.queue)

    def rows(self, name):
        return repeats.read_jsonl(self.labels / name)

    def test_queue_items_are_the_phone_pages_and_crops_match(self):
        pack = self.page.pack({"queue": ["hard"]})
        self.assertEqual(pack["done"], {})
        local = pack["pack"]["local"]
        self.assertEqual((local["queue"], [q["id"] for q in local["queues"]]),
                         ("hard", ["clear", "uncertain", "hard", "random", "repeat"]))
        self.assertIn("of 3 faces left", local["tally"])
        items = pack["pack"]["angles"]
        self.assertEqual({i["key"] for i in items}, {"labels:101_0", "labels:103_0"})   # 102 is labeled
        item = items[0]
        self.assertEqual((item["t"], item["mode"], item["pose"]), ("a", "hard", {"yaw": 25.0, "pitch": -5.0, "roll": 40.0}))
        # train_pack.crop_face: 1.8 x the 80 px box, centred on it, clamped to the 300 x 200 picture.
        self.assertEqual((item["size"], item["box"]), ([144, 144], [32.0, 32.0, 112.0, 112.0]))
        crop = cv2.imdecode(np.frombuffer(self.page.image(item["crop"]), np.uint8), cv2.IMREAD_COLOR)
        self.assertEqual(list(crop.shape[:2][::-1]), item["size"])
        self.assertIsNone(self.page.image("labels/999_0.jpg"))
        self.assertIsNone(self.page.image("elsewhere/101_0.jpg"))
        with self.assertRaises(ValueError):
            self.page.pack({"queue": ["nonsense"]})

    def test_answers_go_straight_into_the_label_files(self):
        out = self.page.save({"batch": "b1", "answers": [
            {"t": "a", "key": "labels:101_0", "mode": "hard", "label": {"yaw": 30, "pitch": 0, "roll": 35},
             "view": -40, "confidence": 7, "reasons": ["rare angle"]},
            {"t": "a", "key": "labels:103_0", "mode": "hard", "skip": True},
            {"t": "a", "key": "labels:999_0", "mode": "hard", "label": {"yaw": 0, "pitch": 0, "roll": 0}},
            {"t": "a", "key": "other:101_0", "mode": "hard", "label": {"yaw": 0, "pitch": 0, "roll": 0}},
            {"t": "a", "key": "labels:103_0", "mode": "hard", "label": {"yaw": 0, "pitch": 120, "roll": 0}},
        ]})
        self.assertTrue(out["ok"])
        self.assertEqual(len(out["left_out"]), 3)          # the saved ones are not held back by these
        self.assertIn("Not saved", out["note"])
        self.assertIn("Labeled 1 hard", out["tally"])
        saved = self.rows("labels.jsonl")[-1]
        sha = hashlib.sha1(self.pictures[101]).hexdigest()
        self.assertEqual((saved["sha1"], saved["filename"], saved["label"], saved["human_confidence"]),
                         (sha, "101.jpg", {"yaw": 30, "pitch": 0, "roll": 35}, 7))
        self.assertEqual(saved["predicted"], {"yaw": 25.0, "pitch": -5.0, "roll": 40.0})
        self.assertEqual(saved["estimator"], "solver library (local review)")
        self.assertEqual({k: saved["source"][k] for k in ("key", "id", "face", "mode", "via", "view", "reasons")},
                         {"key": "101_0", "id": 101, "face": 0, "mode": "hard", "via": "train-page", "view": -40,
                          "reasons": ["rare angle"]})
        self.assertEqual((self.labels / saved["image"]).read_bytes(), self.pictures[101])
        self.assertEqual([r["source"]["key"] for r in self.rows("skipped.jsonl")], ["103_0"])
        self.assertEqual(self.page.pack({"queue": ["hard"]})["pack"]["angles"], [])

    def test_one_browser_face_starts_from_its_saved_review(self):
        item, = self.page.pack({"review": ["101_0"]})["pack"]["angles"]
        self.assertEqual((item["mode"], "start" in item), ("direct", False))
        self.page.save({"answers": [{"t": "a", "key": item["key"], "mode": "direct", "confidence": 9,
                                     "label": {"yaw": 31.0, "pitch": 2.0, "roll": 38.0}}]})
        saved = self.rows("labels.jsonl")[-1]
        self.assertEqual((saved["source"]["mode"], saved["source"]["baseline"]),
                         ("direct", {"yaw": 25.0, "pitch": -5.0, "roll": 40.0}))
        again, = self.page.pack({"review": ["101_0"]})["pack"]["angles"]
        self.assertEqual((again["start"], again["confidence"], again["pose"]),
                         ({"yaw": 31.0, "pitch": 2.0, "roll": 38.0}, 9, {"yaw": 25.0, "pitch": -5.0, "roll": 40.0}))
        with self.assertRaises(ValueError):
            self.page.pack({"review": ["102_0"]})      # not a browser face

    def test_blind_repeat_shows_nothing_of_the_first_label(self):
        before = (self.labels / "labels.jsonl").read_bytes()
        pack = self.page.pack({"queue": ["repeat"]})["pack"]
        item, = pack["angles"]
        self.assertEqual(pack["local"]["tally"], "Blind repeats: 0 of 1 saved")
        # No pose and no label: only the roll of the estimate the first label started from,
        # so the picture can stand upright.
        self.assertEqual(set(item), {"t", "mode", "blind", "key", "lib", "id", "origin", "reasons", "url", "artist",
                                     "characters", "crop", "box", "size", "roll"})
        self.assertEqual(item["roll"], 40.0)
        self.assertNotIn("20.0", json.dumps(item))      # the first label's yaw
        self.assertEqual((item["key"], item["blind"], item["box"]), ("repeat:labels:102_0", True, [32.0, 32.0, 112.0, 112.0]))
        self.assertIsNotNone(self.page.image(item["crop"]))

        out = self.page.save({"answers": [{"t": "a", "key": item["key"], "mode": "repeat", "view": 90, "start": "roll",
                                           "label": {"yaw": 20.0, "pitch": -5.0, "roll": 52.0}, "confidence": 6}]})
        self.assertEqual(out["note"], "Repeat saved · 12.0° from your first label +20.0° / -5.0° / +40.0°")
        self.assertEqual(out["tally"], "Blind repeats: 1 of 1 saved")
        repeat, = self.rows("repeats.jsonl")
        self.assertEqual((repeat["key"], repeat["first_label"], repeat["view"], repeat["tool"], repeat["human_confidence"]),
                         ("102_0", self.first["label"], 90, "train-page", 6))
        self.assertEqual((repeat["start"], repeat["start_roll"]), ("roll", 40.0))
        self.assertEqual(before, (self.labels / "labels.jsonl").read_bytes())
        self.assertEqual(self.page.pack({"queue": ["repeat"]})["pack"]["angles"], [])

        out = self.page.save({"answers": [{"t": "a", "key": item["key"], "mode": "repeat", "skip": True}]})
        self.assertIn("cannot tell", out["note"])
        self.assertTrue(self.rows("repeats.jsonl")[-1]["cannot_tell"])
        self.assertEqual(self.rows("repeats.jsonl")[-1]["start"], "frontal")     # an answer that names no start
        self.assertFalse((self.labels / "skipped.jsonl").exists())


if __name__ == "__main__":
    unittest.main()

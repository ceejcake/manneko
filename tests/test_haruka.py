"""Haruka tagging keeps a record: only untagged images (or ones from other weights) are tagged."""
import csv
import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from manneko.pipeline import haruka


class FakeHaruka:
    version = "haruka-test"
    names = ["1girl", "comic", "realistic", "some_artist", "general"]
    cats = ["general", "general", "general", "artist", "rating"]

    def __call__(self, images):
        self.calls = getattr(self, "calls", 0) + len(images)
        return np.tile(np.array([0.9, 0.5, 0.1, 0.16, 0.8], np.float32), (len(images), 1))

    row = haruka.Haruka.row
    _index = haruka.Haruka._index


class HarukaTest(unittest.TestCase):
    def test_tags_only_new_images(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp)
            (data / "images").mkdir()
            for i in (1, 2):
                cv2.imwrite(str(data / "images" / f"{i}.jpg"), np.full((40, 60, 3), 200, np.uint8))
            fake = FakeHaruka()
            self.assertEqual(haruka.tag_library(data, tagger=fake)["tagged"], 2)
            cv2.imwrite(str(data / "images" / "3.jpg"), np.full((40, 60, 3), 90, np.uint8))
            self.assertEqual(haruka.tag_library(data, tagger=fake)["tagged"], 1)
            self.assertEqual(fake.calls, 3)
            rows = haruka.read_tags(data)
            self.assertEqual(sorted(rows), [1, 2, 3])
            r = rows[3]
            self.assertEqual((r["model"], r["rating"], r["comic"], r["realistic"]), ("haruka-test", "general", "0.500", "0.100"))
            self.assertEqual(json.loads(r["tags"]), {"1girl": 0.9, "comic": 0.5, "some_artist": 0.16})
            with open(data / haruka.OUT_NAME, encoding="utf-8") as fh:
                self.assertEqual(next(csv.reader(fh)), haruka.COLUMNS)

    def test_new_weights_retag(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp)
            (data / "images").mkdir()
            cv2.imwrite(str(data / "images" / "7.jpg"), np.zeros((30, 30, 3), np.uint8))
            haruka.tag_library(data, tagger=FakeHaruka())
            newer = FakeHaruka()
            newer.version = "haruka-newer"
            self.assertEqual(haruka.tag_library(data, tagger=newer)["tagged"], 1)
            self.assertEqual(haruka.read_tags(data)[7]["model"], "haruka-newer")   # latest row wins

    def test_image_is_fitted_on_white(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "wide.png"
            cv2.imwrite(str(path), np.zeros((100, 400, 3), np.uint8))
            arr = haruka.load_image(path)
            self.assertEqual(arr.shape, (3, haruka.SIZE, haruka.SIZE))
            self.assertEqual(int(arr[:, 0, 0].min()), 255)          # padding is white
            self.assertEqual(int(arr[:, haruka.SIZE // 2, 10].max()), 0)


if __name__ == "__main__":
    unittest.main()

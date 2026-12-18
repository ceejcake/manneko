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
    def test_expressions_use_each_groups_cutoff(self):
        self.assertEqual(haruka.expressions({"grin": 0.6, "blush": 0.4, "angry": 0.35, "pout": 0.2}),
                         "smile angry")
        self.assertEqual(haruka.expressions({}), "")

    def test_expression_index_reads_the_tag_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp)
            with open(data / haruka.OUT_NAME, "w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=["id", "tags"])
                w.writeheader()
                w.writerow({"id": 7, "tags": json.dumps({"tongue_out": 0.9, "sweatdrop": 0.55})})
                w.writerow({"id": 8, "tags": json.dumps({"1girl": 0.99})})
            self.assertEqual(haruka.expression_index(data), {7: "tongue sweat", 8: ""})
            self.assertEqual(haruka.expression_index(data / "missing"), {})

    def test_tag_index_keeps_what_is_drawn(self):
        """The browser's index: tags at the cutoff, surest first, most used tag numbered first;
        no artist guesses, ratings or years; only the images asked for."""
        cats = {"1girl": "general", "glasses": "general", "saber_(fate)": "character", "fate_(series)": "copyright",
                "some_artist": "artist", "general": "rating", "2004": "general", "smile": "general"}
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp)
            with open(data / haruka.OUT_NAME, "w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=["id", "tags"])
                w.writeheader()
                w.writerow({"id": 1, "tags": json.dumps({"glasses": 0.6, "1girl": 0.99, "saber_(fate)": 0.9,
                                                         "some_artist": 0.95, "general": 0.9, "2004": 0.5, "smile": 0.2})})
                w.writerow({"id": 2, "tags": json.dumps({"1girl": 0.98, "fate_(series)": 0.4})})
                w.writerow({"id": 3, "tags": json.dumps({"1girl": 0.97})})
            index = haruka.tag_index([(data, {1, 2})], cats)
        self.assertEqual(index["tags"][0], "1girl")
        names = lambda i: [index["tags"][n] for n in index["images"][i]]
        self.assertEqual(names("1"), ["1girl", "saber_(fate)", "glasses"])
        self.assertEqual(names("2"), ["1girl", "fate_(series)"])
        self.assertNotIn("3", index["images"])
        self.assertEqual(dict(zip(index["tags"], index["kinds"])), {"1girl": "g", "saber_(fate)": "c", "glasses": "g", "fate_(series)": "s"})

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

    def test_haruka_tags_decide_exclusion(self):
        from manneko.pipeline import layout
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp)
            cols = layout.COLUMNS
            rows = [  # id, WD comic, WD realistic, gutters v/h, layout.csv verdict
                (1, 0.9, 0.0, 0, 0, "comic 0.90"),     # WD: comic; Haruka: not -> kept
                (2, 0.0, 0.0, 0, 0, ""),               # Haruka: comic -> excluded
                (3, 0.0, 0.0, 2, 0, "gutters 2v 0h"),  # gutters stand whatever the tags
                (4, 0.9, 0.0, 0, 0, "comic 0.90"),     # not tagged by Haruka: layout.csv stands
                (5, 0.0, 0.1, 0, 0, ""),               # photo rule stays with WD
            ]
            with open(data / "layout.csv", "w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=cols)
                w.writeheader()
                for i, comic, real, v, h, why in rows:
                    w.writerow({**{c: "0" for c in cols}, "id": i, "comic": comic, "realistic": real,
                                "gutters_v": v, "gutters_h": h, "excluded": why})
            with open(data / haruka.OUT_NAME, "w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=haruka.COLUMNS)
                w.writeheader()
                for i, comic, real in ((1, "0.050", "0.010"), (2, "0.800", "0.010"), (3, "0.010", "0.010"), (5, "0.010", "0.900")):
                    w.writerow({**{c: "0.000" for c in haruka.KEY_TAGS}, "id": i, "model": "m",
                                "rating": "general", "comic": comic, "realistic": real, "tags": "{}"})
            d = layout.decisions(data)
            self.assertEqual(d[1], "")
            self.assertTrue(d[2].startswith("comic"))
            self.assertEqual(d[5], "")       # Haruka's realistic alone hides nothing
            self.assertEqual(d[3], "gutters 2v 0h")
            self.assertEqual(d[4], "comic 0.90")
            self.assertEqual(layout.excluded_ids(data), {2, 3, 4})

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

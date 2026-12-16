"""One Keep / skip queue over several libraries: unsure faces first, ratings to their own library."""
import csv
import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from manneko import rater


def make_library(root: Path, name: str, scores: dict, origin=None):
    """A library whose faces (image id -> model score) are all measured and scored."""
    data, labels = root / f"data_{name}", root / f"labels_{name}"
    (data / "images").mkdir(parents=True)
    (data / "pose").mkdir()
    with open(data / "final.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "file", "face", "bbox", "yaw", "pitch", "roll", "fit_error"])
        for i in scores:
            w.writerow([i, f"{i}.jpg", 0, "10 10 90 90", 5, 0, 0, 0.05])
    with open(data / "face_detail.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["file", "bbox", "pixels", "share", "detail", "sharpness"])
        for i in scores:
            w.writerow([f"{i}.jpg", "10 10 90 90", 200, 5, 14, 300])
    with open(data / "quality_pred.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["file", "face", "bbox", "overall"])
        for i, s in scores.items():
            if s is not None:
                w.writerow([f"{i}.jpg", 0, "10 10 90 90", s])
    if origin:
        with open(data / "sources.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["id", "source"])
            for i in scores:
                w.writerow([i, origin])
    return rater.Library(name, data, labels)


def ratings(lib):
    path = lib.labels / "quality.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


class RaterTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)

    def test_unsure_faces_come_first_from_every_library(self):
        # 10 faces near the edge in each library, 400 sure ones (far from 0.7) in one of them.
        near = {i: 0.7 + (i % 10) / 100 for i in range(100, 110)}
        sure = {i: 0.05 for i in range(1000, 1400)}
        a = make_library(self.root, "a", {**near, **sure}, origin="pixiv")
        b = make_library(self.root, "b", {i + 100: s for i, s in near.items()})   # Danbooru: no sources.csv
        r = rater.Rater([a, b], seed=1)
        self.enterContext(mock.patch.object(rater, "MIN_POOL", 0))   # only the band itself
        items = r.next(8)["items"]
        self.assertEqual(len(items), 8)
        edge = [f for f in items if f["edge"]]
        self.assertTrue(all(abs(f["qp"] - 0.7) <= 0.15 for f in edge))
        self.assertEqual({f["lib"] for f in edge}, {"a", "b"})          # taking turns between sources
        self.assertEqual(len(edge), 8 - 8 // rater.EXPLORE)               # every 5th is from anywhere
        self.assertTrue(all(f["key"].startswith(f["lib"] + ":") for f in items))
        # A face handed out is not handed out again in this run.
        again = {f["key"] for f in r.next(8)["items"]}
        self.assertFalse(again & {f["key"] for f in items})

    def test_rating_goes_to_its_own_library_and_is_not_asked_again(self):
        a = make_library(self.root, "a", {101: 0.7, 102: 0.72}, origin="twitter")
        b = make_library(self.root, "b", {201: 0.69})
        r = rater.Rater([a, b], seed=2)
        r.rate("b:201_0", "good")
        r.rate("a:101_0", "poor")
        self.assertEqual([(x["key"], x["rating"], x["via"]) for x in ratings(b)], [("201_0", "good", "keep")])
        self.assertEqual([(x["key"], x["rating"]) for x in ratings(a)], [("101_0", "poor")])
        self.assertAlmostEqual(ratings(b)[0]["predicted"], 0.69)
        self.assertEqual([f["key"] for f in rater.Rater([a, b]).next(5)["items"]], ["a:102_0"])
        self.assertEqual(r.status()["rated"], {"a": 1, "b": 1})
        with self.assertRaises(ValueError):
            r.rate("c:1_0", "good")
        with self.assertRaises(ValueError):
            r.rate("a:999_0", "good")

    def test_retrains_after_enough_ratings_and_rescores(self):
        a = make_library(self.root, "a", {i: 0.7 for i in range(100, 104)})
        calls = []

        def fake_train(libs):
            calls.append([lib.name for lib in libs])
            pred = a.data / "quality_pred.csv"
            pred.write_text("file,face,bbox,overall\n103.jpg,0,10 10 90 90,0.71\n", encoding="utf-8")
            later = time.time() + 5
            os.utime(pred, (later, later))
            return "overall         3      0.61    0.50          80%        75%   lambda=1\n"

        r = rater.Rater([a], retrain_every=3, train=fake_train, seed=3)
        for i in (100, 101):
            r.rate(f"a:{i}_0", "good")
        self.assertEqual(calls, [])
        r.rate("a:102_0", "poor")
        r._thread.join()
        s = r.status()
        self.assertEqual(calls, [["a"]])
        self.assertEqual((s["version"], s["since_train"], s["training"]), (1, 0, False))
        self.assertEqual(s["summary"], {"n": 3, "rho": 0.61, "edge_rho": 0.5, "pairs": 0.8, "edge_pairs": 0.75})
        self.assertEqual([(f["key"], f["qp"]) for f in r.next(5)["items"]], [("a:103_0", 0.71)])

    def test_links_go_to_the_source_page(self):
        a = make_library(self.root, "a", {9000000001: 0.7, 9000000002: 0.7})
        (a.data / "sources.csv").write_text(
            "id,source,url,origin\n9000000001,osu,,C:\\osu!\\Songs\\2346962 Some Artist - Song\\bg.jpg\n"
            "9000000002,osu,,\n", encoding="utf-8")
        links = {f["id"]: f["url"] for f in rater.Rater([a]).next(5)["items"]}
        self.assertEqual(links, {9000000001: "https://osu.ppy.sh/beatmapsets/2346962", 9000000002: ""})
        b = make_library(self.root, "b", {5: 0.7})
        self.assertEqual(rater.Rater([b]).next(1)["items"][0]["url"], "https://danbooru.donmai.us/posts/5")

    def test_training_error_is_reported_not_raised(self):
        a = make_library(self.root, "a", {100: 0.7})

        def broken(libs):
            raise RuntimeError("no embeddings")

        s = rater.Rater([a], train=broken).retrain(wait=True)
        self.assertIn("no embeddings", s["error"])
        self.assertEqual(s["version"], 0)


if __name__ == "__main__":
    unittest.main()

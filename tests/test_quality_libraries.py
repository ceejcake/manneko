"""One quality model learns from several libraries and scores each of them."""
import csv
import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

import numpy as np

from manneko.pipeline import quality_model as qm


def make_library(root: Path, name: str, n: int, rng, sharp=True):
    data, labels = root / name, root / f"labels_{name}"
    data.mkdir()
    labels.mkdir()
    good = rng.random(n) > 0.5
    feats = rng.normal(size=(n, 8)).astype(np.float16)
    feats[:, 0] += np.where(good, 2.0, -2.0)          # the signal the model should find
    files = np.array([f"{i}.jpg" for i in range(n)])
    boxes = np.array(["0 0 100 100"] * n)
    np.savez(data / "quality_embed.npz", feats=feats, image=files, face=np.zeros(n, int),
             bbox=boxes, ok=np.ones(n, bool))
    with open(data / "face_detail.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["file", "bbox", "pixels", "share", "detail"] + (["sharpness"] if sharp else []))
        for f in files:
            w.writerow([f, "0 0 100 100", 200, 5.0, 12.0] + ([300.0] if sharp else []))
    with open(labels / "quality.jsonl", "w", encoding="utf-8") as fh:
        for i, f in enumerate(files):
            fh.write(json.dumps({"key": f"{i}_0", "rating": "good" if good[i] else "poor", "saved_ns": i,
                                 "file": f, "bbox": [0, 0, 100, 100], "via": "keep"}) + "\n")
    return data, labels


class LibrariesTest(unittest.TestCase):
    def test_one_model_scores_every_library(self):
        rng = np.random.default_rng(0)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = make_library(root, "hq", 15, rng)
            b = make_library(root, "danbooru", 15, rng, sharp=False)   # an older detail scan
            self.addCleanup(qm.configure, qm.DATA, qm.LABELS)
            qm.do_train(Namespace(write=True, libs=[a, b]))
            for data, labels in (a, b):
                with open(data / "quality_pred.csv", encoding="utf-8") as fh:
                    rows = list(csv.DictReader(fh))
                self.assertEqual(len(rows), 15)
                truth = {json.loads(l)["file"]: json.loads(l)["rating"]
                         for l in (labels / "quality.jsonl").read_text(encoding="utf-8").splitlines()}
                good = [float(r["overall"]) for r in rows if truth[r["file"]] == "good"]
                poor = [float(r["overall"]) for r in rows if truth[r["file"]] == "poor"]
                self.assertGreater(np.mean(good), np.mean(poor))
                # Each library records how many ratings, across every library, made its scores.
                made = json.loads((data / "quality_pred.json").read_text(encoding="utf-8"))
                self.assertEqual(made["ratings"]["overall"], 30)


if __name__ == "__main__":
    unittest.main()

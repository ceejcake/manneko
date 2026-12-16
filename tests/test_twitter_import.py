"""hq import-twitter: likes become numbered images of a local library, once each."""
import csv
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from manneko.pipeline import hq


class TwitterImportTest(unittest.TestCase):
    def test_import_is_numbered_and_rerunnable(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, data = Path(tmp) / "likes", Path(tmp) / "data_twitter"
            src.mkdir()
            rng = np.random.default_rng(1)
            for name in ("1341014166799339523_1.jpg", "1341352919333945344_2.jpg"):
                cv2.imwrite(str(src / name), (rng.random((64, 64, 3)) * 255).astype(np.uint8))
            self.assertEqual(hq.import_twitter(src, data, quiet=True)["imported"], 2)
            cv2.imwrite(str(src / "1400000000000000000_1.jpg"), np.zeros((64, 64, 3), np.uint8))
            counts = hq.import_twitter(src, data, quiet=True)
            self.assertEqual((counts["imported"], counts["known"]), (1, 2))
            with open(data / "sources.csv", encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh))
            self.assertEqual([int(r["id"]) for r in rows], [hq.TWITTER_BASE + i for i in range(3)])
            self.assertEqual({r["source"] for r in rows}, {"twitter"})
            self.assertEqual(rows[0]["url"], "https://x.com/i/status/1341014166799339523")
            self.assertTrue((data / "images" / f"{hq.TWITTER_BASE + 2}.jpg").exists())
            self.assertTrue((data / "selection.csv").exists())


if __name__ == "__main__":
    unittest.main()

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from manneko.pipeline.hq import (assign_splits, dhash, hamming,
                                 load_split, osu_background, osu_creator,
                                 save_split)


def smooth_image(seed):
    rng = np.random.default_rng(seed)
    small = rng.integers(0, 256, (8, 8, 3), dtype=np.uint8)
    return cv2.resize(small, (400, 300), interpolation=cv2.INTER_CUBIC)


class HqHelpersTest(unittest.TestCase):
    def test_dhash_near_duplicates(self):
        a = smooth_image(1)
        big = cv2.resize(a, (1200, 900))
        self.assertLessEqual(hamming(dhash(a), dhash(big)), 6)
        self.assertGreater(hamming(dhash(a), dhash(smooth_image(2))), 20)

    def test_osu_background_variants(self):
        text = ('﻿osu file format v14\r\n[Events]\r\n'
                '//Background and Video events\r\nVideo,0,"v.mp4"\r\n'
                '0,0,"BG Image.JPG",0,0\r\n')
        self.assertEqual(osu_background(text), "BG Image.JPG")
        self.assertIsNone(osu_background("osu file format v14\n[General]\n"))
        self.assertIsNone(osu_background('[Events]\n1,0,"x.mp4"\n'))
        self.assertEqual(osu_creator("[Metadata]\nCreator: Foo Bar\n"), "Foo Bar")
        self.assertEqual(osu_creator("[Metadata]\n"), "")

    def test_split_rules(self):
        def lab(sha, mode="uncertain"):
            return {"sha1": sha, "source": {"mode": mode}}
        s_held = "00000005" + "0" * 32
        s_train = "00000001" + "0" * 32
        s_rand = "00000002" + "0" * 32
        s_near = "00000003" + "0" * 32
        hashes = {s_held: 0, s_train: (1 << 40) - 1, s_rand: ((1 << 20) - 1) << 44,
                  s_near: 0b111}
        split = assign_splits(
            [lab(s_held), lab(s_train), lab(s_rand, "random"), lab(s_near)],
            hashes, {"assigned": {}, "rounds": []})
        a = split["assigned"]
        self.assertEqual(a[s_held]["split"], "heldout")
        self.assertEqual(a[s_train]["split"], "train")
        self.assertEqual(a[s_rand]["split"], "random")
        # near an earlier heldout image (3 bits) despite its own sha1
        self.assertEqual(a[s_near]["split"], "heldout")
        before = {k: dict(v) for k, v in a.items()}
        again = assign_splits([lab(s_held), lab(s_near)], hashes, split)
        self.assertEqual(again["assigned"], before)

    def test_split_inherits_when_added_later(self):
        s_held = "00000005" + "0" * 32
        s_near = "00000003" + "0" * 32
        lab = lambda s: {"sha1": s, "source": None}
        split = assign_splits([lab(s_held)], {s_held: 0},
                              {"assigned": {}, "rounds": []})
        split = assign_splits([lab(s_near)], {s_near: 1}, split)
        self.assertEqual(split["assigned"][s_near]["split"], "heldout")

    def _split(self, assigned):
        return {"assigned": {k: {"hash": h, "split": v}
                             for k, (h, v) in assigned.items()}, "rounds": []}

    def test_precedence_rules(self):
        lab = lambda s, m="uncertain": {"sha1": s, "source": {"mode": m}}
        held, train = "a" * 40, "b" * 40
        base = {held: (0, "heldout"), train: ((1 << 40) - 1, "train")}
        far = (1 << 40) - 1
        # (a) own sha1 says heldout, near a train image -> train
        s_a = "00000005" + "1" * 32
        r = assign_splits([lab(s_a)], {s_a: far ^ 0b11}, self._split(base))
        self.assertEqual(r["assigned"][s_a]["split"], "train")
        # (b) near both held-out and train -> heldout
        s_b = "00000001" + "2" * 32
        split = self._split({held: (0, "heldout"), train: (0xFF, "train")})
        r = assign_splits([lab(s_b)], {s_b: 0b1111}, split)
        self.assertEqual(r["assigned"][s_b]["split"], "heldout")
        # (c) random mode near a held-out image -> random
        s_c = "00000001" + "3" * 32
        r = assign_splits([lab(s_c, "random")], {s_c: 1}, self._split(base))
        self.assertEqual(r["assigned"][s_c]["split"], "random")
        # (d) existing entry unchanged by a different hash/mode
        s_d = "00000001" + "4" * 32
        r = assign_splits([lab(s_d)], {s_d: far}, self._split(base))
        before = dict(r["assigned"][s_d])
        r = assign_splits([lab(s_d, "random")], {s_d: 0}, r)
        self.assertEqual(r["assigned"][s_d], before)

    def test_save_load_round_trip(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "sub" / "split.json"
            split = {"assigned": {"x" * 40: {"hash": (1 << 63) | 5,
                                             "split": "train"}},
                     "rounds": []}
            save_split(path, split)
            self.assertEqual(load_split(path), split)
            self.assertEqual([p.name for p in path.parent.iterdir()],
                             ["split.json"])
            self.assertEqual(load_split(Path(d) / "none.json"),
                             {"assigned": {}, "rounds": []})


if __name__ == "__main__":
    unittest.main()

import unittest

import cv2
import numpy as np

from manneko.pipeline.hq import (assign_splits, dhash, hamming,
                                 osu_background, osu_creator)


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


if __name__ == "__main__":
    unittest.main()

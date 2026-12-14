import contextlib
import csv
import io
import json
import tempfile
import unittest
from unittest import mock
from pathlib import Path

import cv2
import numpy as np

from manneko.pipeline.hq import (OSU_BASE, assign_splits, dhash, hamming,
                                 import_osu, import_pixiv, load_split,
                                 osu_background, osu_creator, save_split)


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


def write_img(path, img):
    ok, buf = cv2.imencode(Path(path).suffix, img)
    assert ok
    buf.tofile(str(path))


def make_set(songs, name, img, bg_name="bg.jpg", on_disk=None, creator="Mapper"):
    folder = songs / name
    folder.mkdir(parents=True)
    (folder / "a.osu").write_text(
        f'osu file format v14\n[Metadata]\nCreator:{creator}\n[Events]\n'
        f'0,0,"{bg_name}",0,0\n', encoding="utf-8")
    if isinstance(img, bytes):
        (folder / (on_disk or bg_name)).write_bytes(img)
    else:
        write_img(folder / (on_disk or bg_name), img)
    return folder


def quiet(fn, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **k)


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


class ImportOsuTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.songs = self.root / "Songs"
        self.songs.mkdir()
        self.data = self.root / "data_hq"

    def _base_sets(self):
        pic = smooth_image(1)
        make_set(self.songs, "1 Artist - A", cv2.resize(pic, (1600, 1000)))
        make_set(self.songs, "2 Artist - B", cv2.resize(pic, (1920, 1200)),
                 bg_name="bg.png")
        make_set(self.songs, "3 Artist - C",
                 cv2.resize(smooth_image(3), (500, 400)))

    def test_import_osu_dedupes_and_ids(self):
        self._base_sets()
        c = quiet(import_osu, self.songs, self.data)
        self.assertEqual((c["imported"], c["duplicate"], c["small"]), (1, 1, 1))
        files = sorted(p.name for p in (self.data / "images").iterdir())
        self.assertEqual(files, ["9000000000.jpg"])
        img = cv2.imdecode(np.fromfile(
            str(self.data / "images" / files[0]), np.uint8), cv2.IMREAD_COLOR)
        self.assertEqual(max(img.shape[:2]), 1200)
        sel = read_csv(self.data / "selection.csv")
        self.assertEqual(list(sel[0]),
                         ["id", "artist", "characters", "copyrights", "url"])
        self.assertEqual([r["id"] for r in sel], [str(OSU_BASE)])

    def test_import_osu_rerun_stable(self):
        self._base_sets()
        quiet(import_osu, self.songs, self.data)
        quiet(import_osu, self.songs, self.data)
        m1 = read_csv(self.data / "osu_manifest.csv")
        self.assertEqual(len(m1), 1)
        make_set(self.songs, "4 Artist - D", cv2.resize(smooth_image(4), (1400, 1000)))
        c = quiet(import_osu, self.songs, self.data)
        self.assertEqual(c["imported"], 1)
        m2 = read_csv(self.data / "osu_manifest.csv")
        self.assertEqual(m2[0], m1[0])
        self.assertEqual(m2[0]["id"], str(OSU_BASE))
        self.assertEqual(m2[1]["id"], str(OSU_BASE + 1))
        self.assertEqual(len(read_csv(self.data / "sources.csv")), 2)
        self.assertEqual(len(list((self.data / "images").iterdir())), 2)

    def test_import_osu_skips_bad_images(self):
        make_set(self.songs, "1 X - bad", b"not an image")
        make_set(self.songs, "2 X - good",
                 cv2.resize(smooth_image(5), (1000, 900)))
        c = quiet(import_osu, self.songs, self.data)
        self.assertEqual(c["unreadable"], 1)
        self.assertEqual(c["imported"], 1)

    def test_import_osu_case_mismatch_and_no_background(self):
        make_set(self.songs, "1 X - case", cv2.resize(smooth_image(6), (1000, 900)),
                 bg_name="BG.JPG", on_disk="bg.jpg")
        (self.songs / "2 X - none").mkdir()
        (self.songs / "2 X - none" / "a.osu").write_text("[General]\n")
        make_set(self.songs, "3 X - missing", b"x", bg_name="gone.jpg",
                 on_disk="other.jpg")
        c = quiet(import_osu, self.songs, self.data)
        self.assertEqual(c["imported"], 1)
        self.assertEqual(c["no_background"], 2)


class ImportPixivTest(unittest.TestCase):
    def test_import_pixiv_moves_and_dedupes(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            src, data = root / "src", root / "data_hq"
            src.mkdir()
            (root / "pixiv").mkdir()
            pic = smooth_image(1)
            write_img(src / "100.jpg", cv2.resize(pic, (900, 1000)))
            write_img(src / "101.jpg", cv2.resize(pic, (1200, 1100)))
            write_img(src / "102.jpg", cv2.resize(smooth_image(2), (500, 600)))
            (src / "103.jpg").write_bytes(b"junk")
            rankings = root / "pixiv" / "rankings.jsonl"
            rankings.write_text("".join(
                json.dumps({"illust_id": i, "user_name": "Art", "title": "T",
                            "rank": 3, "date": "20251101"}) + "\n"
                for i in (100, 101)), encoding="utf-8")
            c = quiet(import_pixiv, src, rankings, data)
            self.assertEqual((c["imported"], c["duplicate"], c["small"],
                              c["unreadable"]), (1, 1, 1, 1))
            self.assertEqual([p.name for p in (data / "images").iterdir()],
                             ["100.jpg"])
            self.assertEqual([p.name for p in (data / "duplicates").iterdir()],
                             ["101.jpg"])
            self.assertFalse((src / "100.jpg").exists())
            sel = read_csv(data / "selection.csv")
            self.assertEqual(sel[0]["artist"], "Art")
            self.assertEqual(read_csv(data / "sources.csv")[0]["year"], "2025")
            c2 = quiet(import_pixiv, src, rankings, data)
            self.assertEqual(c2["imported"], 0)
            self.assertEqual(len(read_csv(data / "sources.csv")), 1)


class ImportSafetyTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.data = self.root / "data_hq"
        self.src = self.root / "src"
        self.src.mkdir()
        (self.root / "pixiv").mkdir()
        self.rank = self.root / "pixiv" / "rankings.jsonl"
        self.rank.write_text("")

    def test_pixiv_src_is_images_dir_refused(self):
        images = self.data / "images"
        images.mkdir(parents=True)
        write_img(images / "5.jpg", cv2.resize(smooth_image(1), (1600, 1000)))
        with self.assertRaises(ValueError):
            quiet(import_pixiv, images, self.rank, self.data)
        self.assertTrue((images / "5.jpg").exists())

    def test_pixiv_existing_dest_not_overwritten(self):
        images = self.data / "images"
        images.mkdir(parents=True)
        (images / "7.jpg").write_bytes(b"keep")
        write_img(self.src / "7.jpg", cv2.resize(smooth_image(1), (900, 900)))
        c = quiet(import_pixiv, self.src, self.rank, self.data)
        self.assertEqual(c["conflict"], 1)
        self.assertEqual((images / "7.jpg").read_bytes(), b"keep")
        self.assertTrue((self.src / "7.jpg").exists())

    def test_pixiv_crash_heals(self):
        write_img(self.src / "9.jpg", cv2.resize(smooth_image(1), (900, 900)))
        from manneko.pipeline import hq
        real = hq._append_row
        with mock.patch.object(hq, "_append_row", side_effect=OSError("boom")):
            with self.assertRaises(OSError):
                quiet(import_pixiv, self.src, self.rank, self.data)
        self.assertTrue((self.src / "9.jpg").exists())
        # crash after the row but before the file lands
        calls = []

        def row_then_fail(*a, **k):
            real(*a, **k)
            calls.append(1)
        with mock.patch.object(hq, "_append_row", row_then_fail), \
                mock.patch.object(hq.shutil, "move", side_effect=OSError("x")):
            with self.assertRaises(OSError):
                quiet(import_pixiv, self.src, self.rank, self.data)
        self.assertEqual(len(read_csv(self.data / "sources.csv")), 1)
        self.assertFalse((self.data / "images" / "9.jpg").exists())
        quiet(import_pixiv, self.src, self.rank, self.data)
        quiet(import_pixiv, self.src, self.rank, self.data)
        self.assertEqual(len(read_csv(self.data / "sources.csv")), 1)
        self.assertTrue((self.data / "images" / "9.jpg").exists())
        self.assertFalse((self.src / "9.jpg").exists())

    def test_osu_crash_heals(self):
        songs = self.root / "Songs"
        songs.mkdir()
        make_set(songs, "1 X - a", cv2.resize(smooth_image(1), (1000, 900)))
        from manneko.pipeline import hq
        real = hq._append_row

        def fail_sources(path, cols, row):
            if Path(path).name == "sources.csv":
                raise OSError("boom")
            real(path, cols, row)
        with mock.patch.object(hq, "_append_row", fail_sources):
            with self.assertRaises(OSError):
                quiet(import_osu, songs, self.data)
        c = quiet(import_osu, songs, self.data)
        quiet(import_osu, songs, self.data)
        self.assertEqual(c["imported"], 1)
        self.assertEqual(len(read_csv(self.data / "sources.csv")), 1)
        self.assertEqual(len(read_csv(self.data / "osu_manifest.csv")), 1)
        self.assertEqual([p.name for p in (self.data / "images").iterdir()],
                         ["9000000000.jpg"])


class PixivOriginalSizeTest(unittest.TestCase):
    def test_small_uses_original_size(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            src, data = root / "src", root / "data_hq"
            src.mkdir()
            (root / "pixiv").mkdir()
            write_img(src / "1.jpg", cv2.resize(smooth_image(1), (1200, 675)))
            write_img(src / "2.jpg", cv2.resize(smooth_image(2), (1200, 720)))
            rankings = root / "pixiv" / "rankings.jsonl"
            rankings.write_text("".join(
                json.dumps({"illust_id": i, "user_name": "A", "title": "T",
                            "rank": 1, "date": "20251101",
                            "width": w, "height": h}) + "\n"
                for i, w, h in ((1, 2400, 1350), (2, 1000, 600))),
                encoding="utf-8")
            c = quiet(import_pixiv, src, rankings, data)
            self.assertEqual((c["imported"], c["small"]), (1, 1))
            self.assertTrue((data / "images" / "1.jpg").exists())
            self.assertTrue((src / "2.jpg").exists())


if __name__ == "__main__":
    unittest.main()

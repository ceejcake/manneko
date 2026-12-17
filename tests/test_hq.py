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


def label_row(sha, key=None, img_id=None, conf=None, yaw=0.0, mode="uncertain"):
    row = {"sha1": sha, "image": f"images/{sha}.jpg", "bbox": [0, 0, 10, 10],
           "label": {"yaw": yaw, "pitch": 0.0, "roll": 0.0}}
    if key is not None or img_id is not None:
        row["source"] = {"key": key, "id": img_id, "face": 0, "mode": mode}
    if conf is not None:
        row["human_confidence"] = conf
    return row


def split_of(**by_sha):
    return {"assigned": {s: {"hash": h, "split": kind}
                         for s, (h, kind) in by_sha.items()}, "rounds": []}


class HumanStreamTest(unittest.TestCase):
    def setUp(self):
        from manneko.pose import pose_net
        self.pn = pose_net
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.images = self.root / "images"
        self.images.mkdir()

    def test_human_rows_split(self):
        a, b, c, d = ("a" * 40, "b" * 40, "c" * 40, "d" * 40)
        for i in (1, 2, 3):
            (self.images / f"{i}.jpg").write_bytes(b"x")
        old = label_row(a, key="k1", img_id=1, yaw=10.0)
        new = label_row(a, key="k1", img_id=1, yaw=20.0)
        rows = [old, label_row(b, key="k2", img_id=2), label_row(c, key="k3", img_id=3, mode="random"),
                new, label_row(d)]        # d: no split entry -> never used
        split = split_of(**{a: (0, "train"), b: (1, "heldout"), c: (2, "random")})
        with contextlib.redirect_stdout(io.StringIO()):
            train = self.pn.human_rows(rows, split, self.images, "train")
            held = self.pn.human_rows(rows, split, self.images, "heldout")
            rand = self.pn.human_rows(rows, split, self.images, "random")
        self.assertEqual(len(train), 1)
        self.assertIs(train[0], new)
        self.assertEqual([r["sha1"] for r in held], [b])
        self.assertEqual([r["sha1"] for r in rand], [c])

    def test_human_rows_random_mode_never_trained(self):
        a, b, c = "a" * 40, "b" * 40, "c" * 40
        for i in (1, 2, 3):
            (self.images / f"{i}.jpg").write_bytes(b"x")
        rand_on_train = label_row(a, key="k1", img_id=1, mode="random")   # image already assigned train
        rand_on_held = label_row(b, key="k2", img_id=2, mode="random")    # image already assigned heldout
        rand_no_entry = label_row(c, key="k3", img_id=3, mode="random")
        rows = [rand_on_train, rand_on_held, rand_no_entry]
        split = split_of(**{a: (0, "train"), b: (1 << 40, "heldout")})
        with contextlib.redirect_stdout(io.StringIO()):
            train = self.pn.human_rows(rows, split, self.images, "train")
            held = self.pn.human_rows(rows, split, self.images, "heldout")
            rand = self.pn.human_rows(rows, split, self.images, "random")
        self.assertEqual(train, [])
        self.assertEqual(held, [])
        self.assertEqual([r["sha1"] for r in rand], [a, b, c])

    def test_human_rows_direct_labels_each_own_key(self):
        a = "a" * 40
        rows = [label_row(a, yaw=1.0), label_row(a, yaw=2.0)]
        with contextlib.redirect_stdout(io.StringIO()):
            got = self.pn.human_rows(rows, split_of(**{a: (0, "train")}), self.images, "train")
        self.assertEqual(len(got), 2)

    def test_human_rows_skip_missing(self):
        a, b = "a" * 40, "b" * 40
        (self.images / "1.jpg").write_bytes(b"x")
        rows = [label_row(a, key="k1", img_id=1), label_row(b, key="k2", img_id=2)]
        split = split_of(**{a: (0, "train"), b: (1, "train")})
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            got = self.pn.human_rows(rows, split, self.images, "train")
        self.assertEqual([r["sha1"] for r in got], [a])
        self.assertIn("1", out.getvalue())

    def test_human_weight(self):
        self.assertAlmostEqual(self.pn.human_weight({"human_confidence": 8}), 0.8)
        self.assertAlmostEqual(self.pn.human_weight({}), 0.5)
        self.assertAlmostEqual(self.pn.human_weight({"human_confidence": None}), 0.5)

    def test_near_held_out(self):
        stems = np.array(["10", "10", "11", "12", "13", "99"])
        dhashes = {"10": 0b1111, "11": (1 << 40) - 1, "12": 0xFF << 50,
                   "13": (1 << 63) | ((1 << 20) - 1)}
        split = split_of(**{"a" * 40: (0, "heldout"), "b" * 40: (0xFF << 50 | 1, "random"),
                            "c" * 40: ((1 << 40) - 1, "train")})
        got = self.pn.near_held_out(stems, dhashes, split)
        # 10: 4 bits from heldout; 12: 1 bit from random; 11 only near a train image;
        # 13 far from everything; 99 has no dHash
        self.assertEqual(got.tolist(), [True, True, False, True, False, False])
        self.assertEqual(self.pn.near_held_out(stems, dhashes, split_of()).tolist(), [False] * 6)

    def test_load_human_train_skips_uncut_and_blank(self):
        a, b, c, d = ("a" * 40, "b" * 40, "c" * 40, "d" * 40)
        data, labels = self.root / "data_hq", self.root / "labels_hq"
        (data / "crops").mkdir(parents=True)
        (data / "images").mkdir()
        labels.mkdir()
        for i in (1, 2, 3, 4):
            (data / "images" / f"{i}.jpg").write_bytes(b"x")
        rows = [label_row(a, key="k1", img_id=1, conf=8, yaw=30.0),
                label_row(b, key="k2", img_id=2),          # crop is blank: image was unreadable
                label_row(d, key="k4", img_id=4),          # held out
                label_row(c, key="k3", img_id=3)]          # labelled after the crops were cut
        (labels / "labels.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows),
                                             encoding="utf-8")
        crops = np.zeros((3, 256, 256, 3), np.uint8)
        crops[0] += 7
        crops[2] += 9
        np.save(data / "crops/labels.npy", crops)
        (data / "crops/labels_index.json").write_text(json.dumps([a, b, d]))
        far = (1 << 40) - 1
        split = split_of(**{a: (far, "train"), b: (far << 1, "train"), c: (far << 2, "train"),
                            d: (3, "heldout")})
        with mock.patch.object(self.pn, "DATA", data), mock.patch.object(self.pn, "LABELS", labels), \
                contextlib.redirect_stdout(io.StringIO()):
            h = self.pn.load_human_train(split)
            self.assertIsNone(self.pn.load_human_train(split_of(**{d: (3, "heldout")})))
        self.assertEqual(len(h["crops"]), 1)
        self.assertEqual(int(h["crops"][0, 0, 0, 0]), 7)
        self.assertAlmostEqual(float(h["weights"][0]), 0.8)
        self.assertEqual(h["rots"].shape, (1, 3, 3))
        want = self.pn.angles_to_matrix_np(np.array([[30.0, 0, 0]], np.float32))
        self.assertTrue(np.allclose(h["rots"], want, atol=1e-5))


    def test_load_human_train_drops_near_held_out(self):
        near, keep, rand_img, held, same_as_rand = ("a" * 40, "b" * 40, "c" * 40, "d" * 40, "e" * 40)
        data, labels = self.root / "data_hq", self.root / "labels_hq"
        (data / "crops").mkdir(parents=True)
        (data / "images").mkdir()
        labels.mkdir()
        for i in range(1, 6):
            (data / "images" / f"{i}.jpg").write_bytes(b"x")
        rows = [label_row(near, key="k1", img_id=1),
                label_row(keep, key="k2", img_id=2, yaw=15.0),
                label_row(rand_img, key="k3", img_id=3, mode="random"),   # its entry says train
                label_row(held, key="k4", img_id=4),
                label_row(same_as_rand, key="k5", img_id=5)]
        (labels / "labels.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows),
                                             encoding="utf-8")
        np.save(data / "crops/labels.npy", np.full((5, 256, 256, 3), 5, np.uint8))
        (data / "crops/labels_index.json").write_text(json.dumps([r["sha1"] for r in rows]))
        far, rh = (1 << 40) - 1, 0xFFFF << 44
        split = split_of(**{near: (0b1111_1111, "train"),          # 8 bits from the held-out hash 0
                            keep: (far, "train"),                    # far from everything
                            rand_img: (rh, "train"),
                            held: (0, "heldout"),
                            same_as_rand: (rh | 0b11, "train")})     # 2 bits from the random image
        with mock.patch.object(self.pn, "DATA", data), mock.patch.object(self.pn, "LABELS", labels), \
                contextlib.redirect_stdout(io.StringIO()):
            h = self.pn.load_human_train(split)
        self.assertEqual(len(h["rots"]), 1)
        want = self.pn.angles_to_matrix_np(np.array([[15.0, 0, 0]], np.float32))
        self.assertTrue(np.allclose(h["rots"], want, atol=1e-5))

    def test_checkpoint_args_load_with_weights_only(self):
        import argparse
        import torch
        args = argparse.Namespace(name="x", data=Path("data_hq"), split=Path("labels_hq/split.json"),
                                  init=None, steps=5)
        buf = io.BytesIO()
        torch.save({"model": {}, "args": self.pn.checkpoint_args(args)}, buf)
        buf.seek(0)
        got = torch.load(buf, map_location="cpu")["args"]
        self.assertEqual(got["data"], str(Path("data_hq")))
        self.assertIsNone(got["init"])
        self.assertEqual(got["steps"], 5)


class PoseDataLabelsIndexTest(unittest.TestCase):
    def test_do_labels_writes_index(self):
        from manneko.pose import pose_data
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            labels, data = root / "labels_hq", root / "data_hq"
            (labels / "images").mkdir(parents=True)
            a, b = "a" * 40, "b" * 40
            write_img(labels / "images" / f"{a}.jpg", cv2.resize(smooth_image(1), (64, 64)))
            rows = [label_row(a), label_row(b)]          # b's image is missing
            (labels / "labels.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows),
                                                 encoding="utf-8")
            args = mock.Mock(labels=labels, data=data)
            quiet(pose_data.do_labels, args)
            self.assertEqual(json.loads((data / "crops/labels_index.json").read_text()), [a, b])
            self.assertEqual(np.load(data / "crops/labels.npy").shape[0], 2)


class GateTest(unittest.TestCase):
    def test_gate_promotes(self):
        from manneko.pipeline.hq import gate
        ok, why = gate({"unsure": 20, "random": 10}, {"unsure": 15, "random": 10.9}, 25, 40)
        self.assertTrue(ok)
        self.assertIsInstance(why, str)

    def test_gate_random_worse(self):
        from manneko.pipeline.hq import gate
        got = gate({"unsure": 20, "random": 10}, {"unsure": 15, "random": 11.2}, 25, 40)
        self.assertEqual(got, (False, "random set worse by 1.2 deg"))

    def test_gate_unsure_not_better(self):
        from manneko.pipeline.hq import gate
        ok, why = gate({"unsure": 20, "random": 10}, {"unsure": 20, "random": 9}, 25, 40)
        self.assertFalse(ok)
        self.assertIn("unsure", why)

    def test_gate_minimum_counts(self):
        from manneko.pipeline.hq import gate
        cur, cand = {"unsure": 20, "random": 10}, {"unsure": 15, "random": 10.9}
        ok, why = gate(cur, cand, 19, 40)
        self.assertFalse(ok)
        self.assertIn("19", why)
        ok, why = gate(cur, cand, 25, 29)
        self.assertFalse(ok)
        self.assertIn("29", why)


def write_labels(labels, rows):
    labels.mkdir(parents=True, exist_ok=True)
    (labels / "labels.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows),
                                         encoding="utf-8")


class RoundTest(unittest.TestCase):
    def setUp(self):
        from manneko.pipeline import hq
        from manneko.pose import pose_net
        self.hq, self.pn = hq, pose_net
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.data, self.labels = self.root / "data_hq", self.root / "labels_hq"
        (self.data / "images").mkdir(parents=True)
        self.models = self.root / "models"
        self.models.mkdir()
        p = mock.patch.object(pose_net, "OUT", self.models)
        p.start()
        self.addCleanup(p.stop)

    def _round(self, candidate=None, **kw):
        """candidate: what the mocked train step saves as the candidate (None saves nothing)."""
        import torch
        out = io.StringIO()

        def fake_step(name, cmd, tag=None):
            if candidate is not None and "train" in [str(c) for c in cmd]:
                torch.save(candidate, self.models / "pose_net_hq_candidate.pt")

        with mock.patch.object(self.hq, "_run_step", side_effect=fake_step) as step, \
                mock.patch("subprocess.run") as run, contextlib.redirect_stdout(out):
            entry = self.hq.run_round(self.data, self.labels, steps=5, **kw)
        return entry, step, run, out.getvalue()

    def test_round_no_labels(self):
        entry, step, run, _ = self._round()
        self.assertIsNone(entry)
        step.assert_not_called()
        run.assert_not_called()
        self.assertEqual(self.hq.load_split(self.labels / "split.json")["rounds"], [])
        write_labels(self.labels, [])
        entry, step, run, _ = self._round()
        self.assertIsNone(entry)
        step.assert_not_called()
        run.assert_not_called()
        self.assertEqual(self.hq.load_split(self.labels / "split.json")["rounds"], [])

    def test_round_too_few_labels_assigns_split_only(self):
        (self.labels / "images").mkdir(parents=True)
        rows = []
        for i in (1, 2):
            sha = f"{i:040x}"
            write_img(self.labels / "images" / f"{sha}.jpg", smooth_image(i))
            (self.data / "images" / f"{i}.jpg").write_bytes(b"x")
            rows.append(label_row(sha, key=f"k{i}", img_id=i))
        rows.append(label_row("f" * 40, key="k3", img_id=3))      # label image gone
        write_labels(self.labels, rows)
        entry, step, run, out = self._round()
        self.assertIsNone(entry)
        step.assert_not_called()
        run.assert_not_called()
        split = self.hq.load_split(self.labels / "split.json")
        self.assertEqual(sorted(split["assigned"]), [f"{1:040x}", f"{2:040x}"])
        self.assertEqual(split["assigned"][f"{1:040x}"]["hash"],
                         dhash(smooth_image(1)))
        self.assertEqual(split["rounds"], [])
        self.assertIn("1 label image", out)
        self.assertIn(str(self.hq.MIN_UNSURE), out)
        self.assertIn(str(self.hq.MIN_RANDOM), out)

    def _enough_labels(self):
        rows, assigned = [], {}
        kinds = ["train"] * 5 + ["heldout"] * 25 + ["random"] * 40
        for i, kind in enumerate(kinds, 1):
            sha = f"{i:040x}"
            (self.data / "images" / f"{i}.jpg").write_bytes(b"x")
            rows.append(label_row(sha, key=f"k{i}", img_id=i,
                                  mode="random" if kind == "random" else "uncertain"))
            assigned[sha] = {"hash": i << 20, "split": kind}
        write_labels(self.labels, rows)
        self.hq.save_split(self.labels / "split.json", {"assigned": assigned, "rounds": []})

    def test_round_promotes_then_keeps(self):
        import torch
        self._enough_labels()
        torch.save({"model": {}, "args": {"pseudo_axes": "all"}}, self.models / "pose_net.pt")
        cand = self.models / "pose_net_hq_candidate.pt"
        scored = {"heldout": 25, "random": 40, "by_library": {}}
        better = ({"pose_net": {"unsure": 20.0, "random": 10.0},
                   "pose_net_hq_candidate": {"unsure": 15.0, "random": 10.5}}, scored, None, {})
        with mock.patch.object(self.hq, "score_models", return_value=better) as sm:
            entry, step, run, _ = self._round(
                candidate={"model": {"w": 1}, "args": {"pseudo_axes": "all"}})
        self.assertEqual(sm.call_args.args[0], ["pose_net", "pose_net_hq_candidate"])
        self.assertTrue(entry["promoted"])
        promoted = self.models / "pose_net_hq.pt"
        self.assertEqual(promoted.read_bytes(), cand.read_bytes())
        self.assertTrue(cand.exists())
        names = [c.args[0] for c in step.call_args_list]
        self.assertEqual(len(names), 4)
        train = [list(map(str, c.args[1])) for c in step.call_args_list if "train" in c.args[1]][0]
        self.assertEqual(train[train.index("--init") + 1], str(self.models / "pose_net.pt"))
        self.assertEqual(train[train.index("--pseudo-axes") + 1], "all")
        self.assertEqual(train[train.index("--name") + 1], "pose_net_hq_candidate")
        self.assertEqual(train[train.index("--steps") + 1], "5")
        flat = [list(map(str, c.args[1])) for c in step.call_args_list]
        self.assertIn("labels", flat[0])
        self.assertIn("pose_net_hq", flat[2])
        self.assertIn("manneko.pose.fuse_pose", flat[3])
        run.assert_not_called()
        split = self.hq.load_split(self.labels / "split.json")
        self.assertEqual(len(split["rounds"]), 1)
        r = split["rounds"][0]
        self.assertEqual(r["counts"], {"train": 5, "heldout": 25, "random": 40})
        self.assertEqual(r["base"], "pose_net")
        self.assertTrue(r["promoted"])
        self.assertEqual(r["scores"]["candidate"], {"unsure": 15.0, "random": 10.5})
        self.assertIsNone(r["scores"]["danbooru_random"])

        # second round: the promoted branch is now the base; a worse candidate is kept out
        worse = ({"pose_net_hq": {"unsure": 15.0, "random": 10.5},
                  "pose_net_hq_candidate": {"unsure": 14.0, "random": 12.0}}, scored, None, {})
        before = promoted.read_bytes()
        with mock.patch.object(self.hq, "score_models", return_value=worse):
            entry, step, run, _ = self._round(
                candidate={"model": {"w": 2}, "args": {"pseudo_axes": "all"}})
        self.assertFalse(entry["promoted"])
        self.assertEqual(entry["reason"], "random set worse by 1.5 deg")
        self.assertEqual(promoted.read_bytes(), before)
        self.assertEqual(len(step.call_args_list), 2)          # no predict / fuse
        train = list(map(str, step.call_args_list[1].args[1]))
        self.assertEqual(train[train.index("--init") + 1], str(promoted))
        split = self.hq.load_split(self.labels / "split.json")
        self.assertEqual([r["promoted"] for r in split["rounds"]], [True, False])
        self.assertEqual(split["rounds"][1]["base"], "pose_net_hq")

    def test_round_also_library_trains_and_predicts_both(self):
        import torch
        self._enough_labels()
        torch.save({"model": {}, "args": {"pseudo_axes": "yr"}}, self.models / "pose_net.pt")
        other_data, other_labels = self.data.parent / "dan_data", self.data.parent / "dan_labels"
        (other_data / "images").mkdir(parents=True)
        other_labels.mkdir()
        write_labels(other_labels, [])
        scored = {"heldout": 25, "random": 40, "by_library": {}}
        better = ({"pose_net": {"unsure": 20.0, "random": 10.0},
                   "pose_net_hq_candidate": {"unsure": 15.0, "random": 10.0}}, scored, None, {})
        with mock.patch.object(self.hq, "score_models", return_value=better) as sm:
            entry, step, run, _ = self._round(candidate={"model": {"w": 1}, "args": {"pseudo_axes": "yr"}},
                                              also=[(other_data, other_labels)])
        self.assertTrue(entry["promoted"])
        self.assertEqual([lib[0] for lib in sm.call_args.args[1]], ["HQ", "dan_labels"])
        flat = [list(map(str, c.args[1])) for c in step.call_args_list]
        train = [f for f in flat if "train" in f][0]
        self.assertEqual(train[train.index("--also-labels") + 1], f"{other_data.resolve()}={other_labels.resolve()}")
        self.assertEqual(sum("labels" in f and "manneko.pose.pose_data" in f for f in flat), 2)
        predicted = [f[f.index("--data") + 1] for f in flat if "predict" in f]
        self.assertEqual(predicted, [str(self.data.resolve()), str(other_data.resolve())])

    def test_round_also_library_random_loss_blocks(self):
        import torch
        self._enough_labels()
        torch.save({"model": {}, "args": {"pseudo_axes": "yr"}}, self.models / "pose_net.pt")
        other_data, other_labels = self.data.parent / "dan_data", self.data.parent / "dan_labels"
        (other_data / "images").mkdir(parents=True)
        other_labels.mkdir()
        write_labels(other_labels, [])
        scored = {"heldout": 25, "random": 40, "by_library": {"HQ random": 20, "dan_labels random": 20}}
        pooled_win = ({"pose_net": {"unsure": 20.0, "random": 10.0},
                       "pose_net_hq_candidate": {"unsure": 15.0, "random": 9.0}}, scored, None,
                      {"pose_net": {"HQ random": 8.0, "dan_labels random": 12.0},
                       "pose_net_hq_candidate": {"HQ random": 9.5, "dan_labels random": 8.5}})
        with mock.patch.object(self.hq, "score_models", return_value=pooled_win):
            entry, *_ = self._round(candidate={"model": {"w": 1}, "args": {"pseudo_axes": "yr"}},
                                    also=[(other_data, other_labels)])
        self.assertFalse(entry["promoted"])
        self.assertEqual(entry["reason"], "HQ random set worse by 1.5 deg")

    def test_round_stale_candidate_not_scored(self):
        import torch
        self._enough_labels()
        torch.save({"model": {}, "args": {"pseudo_axes": "all"}}, self.models / "pose_net.pt")
        stale = self.models / "pose_net_hq_candidate.pt"
        torch.save({"model": {"w": 0}, "args": {"pseudo_axes": "all"}}, stale)
        with mock.patch.object(self.hq, "score_models") as sm, \
                self.assertRaisesRegex(SystemExit, "left no"):
            self._round(candidate=None)                 # train "succeeds" but saves nothing
        sm.assert_not_called()
        self.assertFalse(stale.exists())
        self.assertFalse((self.models / "pose_net_hq.pt").exists())

    def test_label_crops_skips_uncut_and_blank(self):
        a, b, c, d = ("a" * 40, "b" * 40, "c" * 40, "d" * 40)
        rows = [label_row(s, key=f"k{i}") for i, s in enumerate((a, b, c, d))]
        crops = np.zeros((3, 256, 256, 3), np.uint8)
        crops[0] += 7                                     # a
        crops[2] += 9                                     # slot 2 holds another label
        (self.data / "crops").mkdir()
        np.save(self.data / "crops/labels.npy", crops)
        (self.data / "crops/labels_index.json").write_text(json.dumps([a, b, "x" * 40]))
        with contextlib.redirect_stdout(io.StringIO()):
            got, kept = self.hq.label_crops(rows, [rows[3], rows[0], rows[1], rows[2]], self.data)
            none, nothing = self.hq.label_crops(rows, [], self.data)
        self.assertEqual(kept, [rows[0]])
        self.assertEqual(int(got[0, 0, 0, 0]), 7)
        self.assertEqual(nothing, [])

    def test_score_models_network_error(self):
        import torch

        class Ahead(torch.nn.Module):                     # always answers "looking straight ahead"
            def forward(self, x):
                return torch.eye(3).repeat(len(x), 1, 1)

        rows = [label_row("a" * 40, key="k1", img_id=1, yaw=30.0),
                label_row("b" * 40, key="k2", img_id=2, yaw=40.0),
                label_row("c" * 40, key="k3", img_id=3, yaw=10.0, mode="random"),
                label_row("d" * 40, key="k4", img_id=4, yaw=5.0)]      # train: never scored
        write_labels(self.labels, rows)
        for i in range(1, 5):
            (self.data / "images" / f"{i}.jpg").write_bytes(b"x")
        (self.data / "crops").mkdir()
        np.save(self.data / "crops/labels.npy", np.full((4, 256, 256, 3), 90, np.uint8))
        (self.data / "crops/labels_index.json").write_text(json.dumps([r["sha1"] for r in rows]))
        split = split_of(**{"a" * 40: (0, "heldout"), "b" * 40: (1, "heldout"),
                            "c" * 40: (2, "random"), "d" * 40: (3, "train")})
        with mock.patch.object(self.pn, "load_model", return_value=Ahead()), \
                mock.patch.object(self.hq, "_danbooru_random", return_value=None), \
                contextlib.redirect_stdout(io.StringIO()):
            scores, n, dan, per_lib = self.hq.score_models(["m"], [("HQ", self.data, self.labels, split)],
                                                           device="cpu")
        self.assertEqual((n["heldout"], n["random"]), (2, 1))
        self.assertAlmostEqual(per_lib["m"]["HQ unsure"], 35.0, places=3)
        self.assertAlmostEqual(scores["m"]["unsure"], 35.0, places=3)
        self.assertAlmostEqual(scores["m"]["random"], 10.0, places=3)
        self.assertIsNone(dan)


class EmptyReportTest(unittest.TestCase):
    def setUp(self):
        from manneko.pose import pose_net
        self.pn = pose_net

    def test_report_empty_subset(self):
        items = [{"truth": [10.0, 0.0, 0.0], "mode": "uncertain", "edited": False}]
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            geo = self.pn.report("random queue", [[12.0, 0.0, 0.0]], items,
                                 lambda it: it["mode"] == "random")
            none = self.pn.report("all", [], [], None)
        self.assertEqual(len(geo), 0)
        self.assertEqual(len(none), 0)
        self.assertIn("n=  0", out.getvalue())

    def test_evaluate_no_labels(self):
        empty = (np.zeros((0, 256, 256, 3), np.uint8), [])
        out = io.StringIO()
        with mock.patch.object(self.pn, "load_human", return_value=empty), \
                mock.patch.object(self.pn, "predict") as pr, contextlib.redirect_stdout(out):
            res, ang, gap = self.pn.evaluate(None, "cpu")
        pr.assert_not_called()
        self.assertEqual(res, {})
        self.assertEqual(len(ang), 0)
        self.assertIn("no human labels", out.getvalue())

    def test_evaluate_header_under_split(self):
        items = [{"truth": [0.0, 0.0, 0.0], "mode": "random", "edited": True}]
        human = (np.zeros((1, 256, 256, 3), np.uint8), items)
        rot = (np.eye(3, dtype=np.float32)[None], np.zeros(1, np.float32))
        for split, want, not_want in ((False, "never trained on", "train split included"),
                                      (True, "train split included", "never trained on")):
            out = io.StringIO()
            with mock.patch.object(self.pn, "load_human", return_value=human), \
                    mock.patch.object(self.pn, "predict", return_value=rot), \
                    contextlib.redirect_stdout(out):
                res, _, _ = self.pn.evaluate(None, "cpu", split=split)
            self.assertIn(want, out.getvalue())
            self.assertNotIn(not_want, out.getvalue())
            self.assertEqual(len(res["random queue"]), 1)


class AppTemplateTest(unittest.TestCase):
    def test_template_falls_back_to_danbooru(self):
        from manneko import app
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "data").mkdir()
            shared = root / "data" / "template_fitted.json"
            shared.write_text("{}")
            hq = root / "data_hq"
            (hq / "pose_fitted").mkdir(parents=True)
            with mock.patch.object(app, "ROOT", root), mock.patch.object(app, "SOLVER_ONLY", False):
                self.assertEqual(app.template_file(root / "data"), shared)
                self.assertEqual(app.template_file(hq), shared)
                self.assertEqual(app.fitted_path(hq, True), hq / "pose_fitted" / "results.csv")
                self.assertIsNone(app.fitted_path(hq, False))
                own = hq / "template_fitted.json"
                own.write_text("{}")
                self.assertEqual(app.template_file(hq), own)
                own.unlink()
                shared.unlink()
                self.assertIsNone(app.template_file(hq))
                self.assertIsNone(app.fitted_path(hq, True))


class PixivDownloadTodoTest(unittest.TestCase):
    def test_imported_works_not_refetched(self):
        from manneko.pipeline import pixiv_ranking as pr
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            hq = root / "data_hq"
            incoming = hq / "incoming"
            for sub in (incoming, hq / "images", hq / "duplicates"):
                sub.mkdir(parents=True)
            (incoming / "1.jpg").write_bytes(b"x")              # staged
            (hq / "images" / "2.jpg").write_bytes(b"x")         # imported
            (hq / "duplicates" / "3.jpg").write_bytes(b"x")     # a duplicate
            (hq / "duplicates" / "4_1234.jpg").write_bytes(b"x")  # a renamed duplicate
            with open(hq / "sources.csv", "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=["id", "source"])
                w.writeheader()
                w.writerow({"id": "5", "source": "pixiv"})       # row, file elsewhere
            keep = [{"illust_id": i} for i in range(1, 8)]
            todo = pr.todo_works(keep, incoming, hq)
            self.assertEqual([w["illust_id"] for w in todo], [6, 7])
            self.assertEqual(len(pr.todo_works(keep, incoming, root / "nothing")), 6)


class PixivReportTest(unittest.TestCase):
    def test_report_only_pixiv(self):
        import argparse
        from manneko.pose import estimate_pose as ep
        from manneko.pipeline import pixiv_ranking as pr
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            data, hq = root / "data", root / "data_hq"
            (data / "pixiv").mkdir(parents=True)
            (hq / "images").mkdir(parents=True)
            (hq / "pose").mkdir()
            (data / "pixiv" / "rankings.jsonl").write_text(json.dumps(
                {"illust_id": 100, "rank": 3, "date": "20251101", "rating_count": 1,
                 "view_count": 1, "user_name": "A"}) + "\n", encoding="utf-8")
            osu = str(OSU_BASE + 1)
            with open(hq / "sources.csv", "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=["id", "source"])
                w.writeheader()
                w.writerow({"id": "100", "source": "pixiv"})
                w.writerow({"id": "101", "source": "pixiv"})
                w.writerow({"id": osu, "source": "osu"})
            rows = []
            for img in ("100", "101", osu):
                row = {k: "" for k in ep.RESULT_FIELDS}
                row.update(image=f"{img}.jpg", face="0", bbox="0 0 300 300", yaw="10", pitch="0",
                           roll="0", n_points="11", rel_error="0.02", det_score="0.99",
                           ambiguous="False")
                rows.append(row)
            with open(hq / "pose" / "results.csv", "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=ep.RESULT_FIELDS)
                w.writeheader()
                w.writerows(rows)
            (hq / "pose" / "processed.txt").write_text(
                "\n".join(f"{i}.jpg" for i in ("100", "101", osu)), encoding="utf-8")
            args = argparse.Namespace(data=data, images=hq / "images", pose=hq / "pose",
                                      min_face_score=0.7, min_points=9, max_error=0.15)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                pr.cmd_report(args)
            self.assertIn("Images measured: 2 ", out.getvalue())
            page = (data / "pixiv" / "gallery.html").read_text(encoding="utf-8")
            self.assertIn("../../data_hq/images/100.jpg", page)
            self.assertIn("../../data_hq/images/101.jpg", page)
            self.assertNotIn(osu, page)


if __name__ == "__main__":
    unittest.main()

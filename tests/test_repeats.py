"""Blind repeat labels: which faces are asked again, what the page learns, what is saved."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from manneko import app
from manneko.eval import eval_repeats
from manneko.pose import repeats

FIRST = {"yaw": 30.0, "pitch": -10.0, "roll": 5.0}


class RepeatsTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        root = Path(self._tmp.name)
        self.hq = repeats.Library("labels_hq", root / "data_hq", root / "labels_hq")
        self.dan = repeats.Library("labels", root / "data", root / "labels")
        (self.hq.data).mkdir()
        (self.dan.data).mkdir()
        sources = ["id,source"]
        # 12 faces per HQ origin and set, 3 Danbooru faces per set, plus training labels.
        rows, split = {self.hq: [], self.dan: []}, {self.hq: {}, self.dan: {}}
        n = 0
        for lib, origin, count in ((self.hq, "pixiv", 12), (self.hq, "osu", 12), (self.dan, "", 3)):
            for mode, kind in (("random", "random"), ("clear", "heldout"), ("clear", "train")):
                for _ in range(count):
                    n += 1
                    sha = f"{n:040x}"
                    if origin:
                        sources.append(f"{n},{origin}")
                    split[lib][sha] = {"hash": n, "split": "train" if mode == "random" else kind}
                    rows[lib].append({
                        "sha1": sha, "filename": f"{n}.jpg", "image": f"images/{sha}.jpg", "face": 0,
                        "bbox": [10.0, 10.0, 90.0, 90.0], "predicted": {"yaw": 34.0, "pitch": -10.0, "roll": 5.0},
                        "label": dict(FIRST), "human_confidence": 8, "saved_ns": n,
                        "source": {"key": f"{n}_0", "id": n, "face": 0, "mode": mode}})
        (self.hq.data / "sources.csv").write_text("\n".join(sources) + "\n", encoding="utf-8")
        for lib in (self.hq, self.dan):
            (lib.labels / "images").mkdir(parents=True)
            for row in rows[lib]:
                (lib.labels / row["image"]).write_bytes(b"jpeg")
            (lib.labels / "labels.jsonl").write_text(
                "".join(json.dumps(r) + "\n" for r in rows[lib]), encoding="utf-8")
            (lib.labels / "split.json").write_text(json.dumps({"assigned": split[lib]}), encoding="utf-8")
        self.libs = [self.hq, self.dan]

    def test_plan_balances_groups_and_keeps_training_faces_out(self):
        todo, stats = repeats.plan(self.libs, per_group=8)
        groups = {}
        for face in todo:
            groups.setdefault((face["origin"], face["set"]), []).append(face)
        self.assertEqual({g: len(f) for g, f in groups.items()},
                         {("pixiv", "random"): 8, ("pixiv", "difficult"): 8, ("osu", "random"): 8,
                          ("osu", "difficult"): 8, ("danbooru", "random"): 3, ("danbooru", "difficult"): 3})
        self.assertEqual(stats, {"target": 38, "saved": 0, "cannot_tell": 0})
        # 27 labels a library were made for training: never asked again.
        self.assertEqual([len(repeats.first_labels(lib)) for lib in self.libs], [48, 6])
        # Shuffled across libraries, and the same order every time.
        self.assertGreater(len({f["library"] for f in todo[:10]}), 1)
        again = repeats.plan(self.libs, per_group=8)[0]
        self.assertEqual([f["key"] for f in todo], [f["key"] for f in again])

    def test_save_keeps_first_labels_and_counts_toward_the_quota(self):
        before = (self.hq.labels / "labels.jsonl").read_bytes()
        todo, _ = repeats.plan(self.libs, per_group=8)
        face = next(f for f in todo if f["library"] == "labels_hq")
        out = repeats.save(self.hq, {"key": face["key"], "label": {"yaw": 30.0, "pitch": -10.0, "roll": 15.0},
                                     "human_confidence": 6, "view": 90, "tool": "train-page"})
        self.assertEqual(out["first"], {"label": FIRST, "human_confidence": 8})
        self.assertAlmostEqual(out["difference"], 10.0, places=1)   # a pure 10 degree tilt
        self.assertEqual(before, (self.hq.labels / "labels.jsonl").read_bytes())
        saved = json.loads((self.hq.labels / "repeats.jsonl").read_text(encoding="utf-8"))
        self.assertEqual((saved["first_label"], saved["first_predicted"]["yaw"], saved["set"]),
                         (FIRST, 34.0, face["set"]))
        self.assertEqual((saved["view"], saved["tool"], saved["start"]), (90, "train-page", "frontal"))
        other = next(f for f in todo if f["library"] == "labels")
        self.assertNotIn("difference", repeats.save(self.dan, {"key": other["key"], "cannot_tell": True}))

        left, stats = repeats.plan(self.libs, per_group=8)
        self.assertEqual(stats, {"target": 38, "saved": 2, "cannot_tell": 1})
        self.assertEqual({f["key"] for f in todo} - {f["key"] for f in left}, {face["key"], other["key"]})
        scored, unsure = repeats.pairs(self.hq)
        self.assertEqual((len(scored), len(unsure), len(repeats.pairs(self.dan)[1])), (1, 0, 1))

    def test_save_rejects_other_faces_and_bad_answers(self):
        train = next(json.loads(line) for line in (self.hq.labels / "labels.jsonl").read_text().splitlines()
                     if json.loads(line)["source"]["key"] not in repeats.first_labels(self.hq))
        key = next(iter(repeats.first_labels(self.hq)))
        for payload in ({"key": train["source"]["key"], "label": FIRST},
                        {"key": key, "label": {"yaw": 0, "pitch": 120, "roll": 0}},
                        {"key": key, "label": None},
                        {"key": key, "label": FIRST, "human_confidence": 11}):
            with self.assertRaises(ValueError):
                repeats.save(self.hq, payload)
        self.assertFalse((self.hq.labels / "repeats.jsonl").exists())

    def test_checker_queue_reports_progress_only(self):
        """The faces themselves are listed by the training page (test_train_page.py)."""
        queue = app.LabelQueue(self.hq.data, self.hq.labels, fitted=False)
        queue.repeat_libraries.append(self.dan)
        out = queue.next("repeat", 100)
        self.assertEqual(out, {"items": [], "stats": {"repeat": {"target": 38, "saved": 0, "cannot_tell": 0},
                                                      "total": 38}})

    def test_report_compares_the_two_labels_and_a_saved_table(self):
        key = next(k for k, f in repeats.first_labels(self.hq).items() if f["origin"] == "osu")
        stem = key.split("_")[0]
        repeats.save(self.hq, {"key": key, "label": {"yaw": 30.0, "pitch": -10.0, "roll": 17.0}})
        table = self.hq.data / "pose_v2" / "results.csv"
        table.parent.mkdir()
        table.write_text(f"image,face,yaw,pitch,roll\n{stem}.jpg,0,30.0,-10.0,11.0\n", encoding="utf-8")
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            eval_repeats.main(["--library", f"{self.hq.data}={self.hq.labels}"])
        text = printed.getvalue()
        self.assertIn("1 repeats with a pose, 0 answered cannot tell", text)
        self.assertRegex(text, r"first label vs repeat: +mean 12\.00")
        self.assertRegex(text, r"original v2 vs first label: +mean 6\.00")
        self.assertRegex(text, r"original v2 vs their midpoint: +mean 0\.00")
        self.assertIn("first label 4.00 deg, blind repeat", text)   # the first label started 4 deg off
        self.assertNotIn("roll was given", text)

    def test_three_way_split_recovers_independent_errors(self):
        """Errors of 3, 4 and 5 degrees whose signs are uncorrelated across four faces."""
        def poses(size, signs):
            return [{"yaw": 30.0, "pitch": -10.0, "roll": 5.0 + size * s} for s in signs]
        split = eval_repeats.three_way(poses(3, (1, 1, -1, -1)), poses(4, (1, -1, 1, -1)), poses(5, (1, -1, -1, 1)))
        for got, want in zip(split, (3, 4, 5)):
            self.assertAlmostEqual(got, want, places=4)

    def test_report_keeps_given_roll_apart(self):
        keys = [k for k, f in repeats.first_labels(self.hq).items() if f["origin"] == "pixiv"][:2]
        repeats.save(self.hq, {"key": keys[0], "label": {"yaw": 30.0, "pitch": -10.0, "roll": 9.0}})
        saved = repeats.save(self.hq, {"key": keys[1], "start": "roll",
                                       "label": {"yaw": 36.0, "pitch": -10.0, "roll": 5.0}})
        self.assertAlmostEqual(saved["difference"], 6.0, places=1)
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            eval_repeats.main(["--library", f"{self.hq.data}={self.hq.labels}"])
        text = printed.getvalue()
        self.assertIn("roll was given for 1 of 2; roll judged from nothing: mean 4.00 (n=1)", text)
        self.assertIn("Started from nothing: 4.00 deg from the first label (n=1); "
                      "started upright from the estimated roll: 6.00 deg (n=1).", text)
        with self.assertRaises(SystemExit):
            eval_repeats.main(["--library", f"{self.dan.data}={self.dan.labels}"])


if __name__ == "__main__":
    unittest.main()

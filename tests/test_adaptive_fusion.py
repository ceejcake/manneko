"""Library and live checks for optional HQ landmark weighting."""

import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from manneko.pose import fuse_pose, pose_fusion as pf, yaw_calibration


class AdaptiveFusionTest(unittest.TestCase):
    solver = dict(yaw=8, pitch=11, roll=179, n_points=11, rel_error=.02,
                  ambiguous=False, det_score=1.)
    net = (0, 0, -179)

    def test_origin_and_fit_control_only_the_blend(self):
        baseline = pf.fuse(self.solver, self.net, 1)
        for origin, expected in [("pixiv", 2), ("osu", 1)]:
            result = pf.fuse(self.solver, self.net, 1, adaptive_origin=origin)
            np.testing.assert_allclose([result[k] for k in ("yaw", "pitch", "roll")],
                                       [expected, expected, 179.4])
            for field in ("source", "gap", "conf", "reasons"):
                self.assertEqual(result[field], baseline[field])
        for origin in ("danbooru", "twitter", ""):
            self.assertEqual(pf.fuse(self.solver, self.net, 1, adaptive_origin=origin), baseline)
        weak, source = pf.adaptive_blend((8, 8, 179), self.net, 40, "pixiv")
        np.testing.assert_allclose(weak, [1, 1, -179.8])
        self.assertEqual(source, "both")
        self.assertEqual(pf.adaptive_blend((8, 8, 179), self.net, 0, "osu"), (self.net, "network"))

    def test_disagreement_and_missing_estimates_keep_their_fallback(self):
        for solver, net in [(None, self.net), (self.solver, None), (self.solver, self.net)]:
            options = dict(agreement_net=(65, 0, 0))
            before = pf.fuse(solver, net, 1, **options)
            self.assertNotEqual(before["source"], "both")
            self.assertEqual(pf.fuse(solver, net, 1, adaptive_origin="pixiv", **options), before)

    def test_reuse_saved_angles_and_decisions(self):
        with tempfile.TemporaryDirectory() as folder:
            data = Path(folder)
            profile = yaw_calibration.PROFILES["hq-adaptive"]
            baseline = data / yaw_calibration.PROFILES["hq-multi"].folder / "results.csv"
            baseline.parent.mkdir()
            (data / "sources.csv").write_text("id,source\n1,pixiv\n2,osu\n3,twitter\n4,osu\n")
            row = dict(self.solver, image="", solver_yaw=8, solver_pitch=11, solver_roll=179,
                       net_yaw=0, net_pitch=0, net_roll=-179, yaw=4, pitch=4, roll=179.4,
                       source="both", conf=77, gap=10)
            with baseline.open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=row)
                writer.writeheader()
                for i in range(1, 6):
                    writer.writerow(dict(row, image=f"{i}.jpg", source="network" if i == 4 else "both"))
            original = baseline.read_bytes()
            fuse_pose.main(["--data", folder, "--calibrated", "hq-adaptive"])
            self.assertEqual(original, baseline.read_bytes())
            with (data / profile.folder / "results.csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([float(r["yaw"]) for r in rows], [2, 1, 4, 4, 4])

            # Publishing the preview: it becomes pose_v2/results.csv, and the table it replaces stays.
            published = data / "pose_v2" / "results.csv"
            with self.assertRaises(FileNotFoundError):
                fuse_pose.main(["--data", folder, "--promote", "hq-adaptive"])
            published.parent.mkdir()
            published.write_bytes(original)
            preview = (data / profile.folder / "results.csv").read_bytes()
            fuse_pose.main(["--data", folder, "--promote", "hq-adaptive"])
            kept = published.with_name("results_before-hq-adaptive.csv")
            self.assertEqual((published.read_bytes(), kept.read_bytes()), (preview, original))
            fuse_pose.main(["--data", folder, "--promote", "hq-adaptive"])      # again: nothing to do
            self.assertEqual(kept.read_bytes(), original)
            published.write_bytes(original.replace(b"1.jpg", b"9.jpg"))         # other faces
            with self.assertRaises(ValueError):
                fuse_pose.main(["--data", folder, "--promote", "hq-adaptive"])
            self.assertTrue(all(r["conf"] == "77" and r["gap"] == "10" for r in rows))

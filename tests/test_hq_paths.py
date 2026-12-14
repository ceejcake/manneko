import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from manneko import ROOT
from manneko.pose import estimate_pose as ep
from manneko.pose import fuse_pose


class HqPathsTest(unittest.TestCase):
    def test_fuse_pose_data_option(self):
        with tempfile.TemporaryDirectory() as folder:
            tmp = Path(folder)
            (tmp / "pose_fitted").mkdir()
            (tmp / "pose_net").mkdir()
            row = {k: "" for k in ep.RESULT_FIELDS}
            row.update(image="1.jpg", face="0", bbox="0 0 10 10", yaw="10", pitch="0", roll="0",
                       n_points="11", rel_error="0.02", det_score="0.99", ambiguous="False")
            with open(tmp / "pose_fitted/results.csv", "w", newline="", encoding="utf8") as fh:
                writer = csv.DictWriter(fh, fieldnames=ep.RESULT_FIELDS)
                writer.writeheader()
                writer.writerow(row)
            np.savez(tmp / "pose_net/library.npz", image=np.array(["1.jpg"]), face=np.array(["0"]),
                     bbox=np.array(["0 0 10 10"]), angles=np.array([[12, 0, 0]], np.float32),
                     flip_gap=np.array([1.0], np.float32))
            fuse_pose.main(["--data", str(tmp)])
            with open(tmp / "pose_v2/results.csv", encoding="utf8") as fh:
                rows = list(csv.DictReader(fh))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["source"], "both")
            self.assertGreaterEqual(float(rows[0]["conf"]), 80)

    def test_pose_net_defaults(self):
        from manneko.pose import pose_net
        self.assertEqual(pose_net.DATA, ROOT / "data")
        self.assertEqual(pose_net.SYNTH_DATA, ROOT / "data")
        self.assertEqual(pose_net.LABELS, ROOT / "labels")


if __name__ == "__main__":
    unittest.main()

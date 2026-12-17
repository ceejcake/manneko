import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from manneko import app
from manneko.pipeline import hq
from manneko.pose import estimate_pose, fuse_pose, pose_fusion, yaw_calibration as cal


class YawCalibrationTest(unittest.TestCase):
    def test_rounding_requires_a_unique_nearby_box_for_the_same_face(self):
        poses = {("a.jpg", "0", "0 0 10 10"): {"yaw": 20},
                 ("b.jpg", "0", "0 0 10 10"): {"yaw": 30},
                 ("b.jpg", "0", "0 0 11 11"): {"yaw": 40}}
        rows = [dict(file="a.jpg", face="0", bbox="1 0 10 11"),
                dict(file="a.jpg", face="0", bbox="2 0 10 10"),
                dict(file="a.jpg", face="1", bbox="0 0 10 10"),
                dict(file="b.jpg", face="0", bbox="1 0 10 10")]
        app.match_rounded_boxes(poses, rows)
        self.assertEqual(len(poses), 4)
        self.assertEqual(poses["a.jpg", "0", "1 0 10 11"]["yaw"], 20)

    def test_tilt_and_mirror_do_not_change_the_correction(self):
        original = Rotation.from_euler("YXZ", [[-25, 12, -8]], degrees=True).as_matrix()
        turn = Rotation.from_euler("z", 125, degrees=True).as_matrix()
        mirror = np.diag([-1, 1, 1])
        adjusted = cal.correct(original, 20)
        np.testing.assert_allclose(cal.correct(turn @ original, 20), turn @ adjusted)
        np.testing.assert_allclose(cal.correct(mirror @ original @ mirror, 20), mirror @ adjusted @ mirror)
        self.assertIs(cal.correct(original, 0), original)

    def test_fit_and_bounds(self):
        raw = Rotation.from_euler("y", [[0], [-20], [30], [90], [130]], degrees=True).as_matrix()
        target = cal.correct(raw, 18)
        np.testing.assert_allclose(target[[0, 3, 4]], raw[[0, 3, 4]])
        self.assertAlmostEqual(cal.fit(raw, target, np.ones(len(raw))), 18, places=4)
        self.assertAlmostEqual(cal.fit(raw, cal.correct(raw, 60), np.ones(len(raw))), 32, places=4)
        self.assertEqual(cal.fit(raw, raw, np.ones(len(raw))), 0)

    def test_danbooru_fit_and_fusion_keep_original_agreement(self):
        profile = cal.PROFILES["danbooru"]
        raw = Rotation.from_euler("y", [[-16], [23], [45]], degrees=True).as_matrix()
        corrected = cal.correct(raw, 25, profile)
        self.assertAlmostEqual(cal.fit(raw, corrected, np.ones(3), profile), 25, places=4)
        yaw = estimate_pose.rotation_to_angles(corrected[0])[0]
        solver = dict(yaw=35, pitch=3, roll=0, n_points=11, rel_error=.02, det_score=1, ambiguous=False)
        # The raw 19-degree gap calls for a blend. Calibration on its own would drop the solver.
        self.assertEqual(pose_fusion.fuse(solver, (yaw, 0, 0), 1)["source"], "network")
        result = pose_fusion.fuse(solver, (yaw, 0, 0), 1, agreement_net=(16, 0, 0))
        self.assertEqual(result["source"], "both")
        self.assertEqual(result["gap"], 19)
        self.assertAlmostEqual(result["yaw"], (35 + yaw) / 2)

    def test_exclusion_only_library_contributes_no_training_rows(self):
        from manneko.pose import pose_net as pn
        def lib(name, held):
            split = {"assigned": {name: {"split": "heldout", "hash": held}}}
            return (Path(name), Path(name), split, [])
        target, hq_lib = lib("danbooru", 42), lib("hq", 17)
        with patch.object(pn, "_human_train_one", return_value=None) as load:
            pn.pooled_human_train([target], protect=[hq_lib])
        load.assert_called_once()
        self.assertEqual(load.call_args.args[:-1], target)
        np.testing.assert_array_equal(load.call_args.args[-1], [17, 42])

    def test_preview_preserves_default_table_and_uses_checkpoint_strength(self):
        import torch
        from manneko.pose import pose_net as pn
        with tempfile.TemporaryDirectory() as folder, patch.object(pn, "OUT", Path(folder)):
            data = Path(folder)
            for name in ("pose_fitted", "pose_v2", "pose_net"):
                (data / name).mkdir()
            original = data / "pose_v2/results.csv"
            original.write_text("unchanged")
            with (data / "pose_fitted/results.csv").open("w", newline="") as fh:
                writer = csv.DictWriter(fh, fieldnames=estimate_pose.RESULT_FIELDS)
                writer.writeheader()
                writer.writerow(dict(image="1.jpg", face="0", bbox="1 2 3 4", det_score=1))
            angles = np.array([[25, 0, 0]], dtype=np.float32)
            rot = pn.angles_to_matrix_np(angles)
            np.savez(data / "pose_net/library.npz", image=["1.jpg"], face=["0"], bbox=["1 2 3 4"],
                     angles=angles, rot=rot, flip_gap=[1], checkpoint=hq.PROMOTED)
            shared = cal.PROFILES["shared"]
            torch.save({"yaw_strength": 20.0}, data / f"{shared.checkpoint}.pt")
            fuse_pose.main(["--data", folder, "--calibrated"])
            self.assertEqual(app.fitted_path(data, True), original)
            self.assertEqual(original.read_text(), "unchanged")
            with patch.object(app, "CALIBRATION", shared):
                with app.fitted_path(data, True).open() as fh:
                    row = next(csv.DictReader(fh))
            self.assertEqual(row["source"], "network")
            self.assertAlmostEqual(float(row["yaw"]), 25 - 20 * np.sin(np.deg2rad(25))
                                   * np.cos(np.deg2rad(25)) ** 6, delta=0.051)
            shared_csv = data / shared.folder / "results.csv"
            before = shared_csv.read_bytes()
            dan = cal.PROFILES["danbooru"]
            torch.save({"yaw_strength": 20.0, "yaw_profile": "danbooru"}, data / f"{dan.checkpoint}.pt")
            fuse_pose.main(["--data", folder, "--calibrated", "danbooru"])
            with patch.object(app, "CALIBRATION", dan):
                with app.fitted_path(data, True).open() as fh:
                    separate = next(csv.DictReader(fh))
            self.assertGreater(float(separate["yaw"]), float(row["yaw"]))
            self.assertEqual(shared_csv.read_bytes(), before)

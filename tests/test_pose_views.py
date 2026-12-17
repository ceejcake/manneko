"""CPU checks for the optional extra views."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from manneko.pose import fuse_pose, pose_net as pn, yaw_calibration


def readings(rolls, gaps):
    rotations = Rotation.from_euler("z", np.array(rolls)[:, None], degrees=True).as_matrix()
    return rotations.astype(np.float32), np.array(gaps)


class PoseViewsTest(unittest.TestCase):
    def test_tilted_subset_wraparound_and_mirror_check(self):
        crops = np.arange(3)
        model = SimpleNamespace(yaw_profile=yaw_calibration.PROFILES["danbooru"])
        base, gaps = readings([0, 179, 75], [2, 3, 4])
        predictions = [
            (base, gaps),
            readings([10, -179, 20], [1, 1, 1]),
            readings([100, 85], [1, 1]),
            readings([169, 80], [4, 2]),
        ]
        with patch.object(pn, "_predict_raw", side_effect=predictions) as predict:
            result, wobble, agreement = pn.predict(model, crops, "cpu", turn_deg=np.array([0, 180, 270]),
                                                  multiview="danbooru", for_fusion=True)
        # 179 and -179 average across the wrap. The unreliable 169 and both
        # distant guesses are excluded. Agreement still uses the original angles.
        np.testing.assert_allclose(result, readings([5, 180, 80], gaps)[0], atol=1e-6)
        np.testing.assert_array_equal(wobble, gaps)
        np.testing.assert_allclose(agreement[:, 2], [0, 179, 75], atol=1e-5)
        for call in predict.call_args_list[2:]:
            np.testing.assert_array_equal(call.args[1], [1, 2])
            np.testing.assert_array_equal(call.args[6], [180, 270])
        self.assertEqual(predict.call_args_list[-1].args[4], 0)

    def test_no_extra_tilt_passes_on_upright_heads(self):
        base, gaps = readings([0], [2])
        with patch.object(pn, "_predict_raw", return_value=readings([135], [1])) as predict:
            result = pn.refine_views(None, np.arange(1), "cpu", base, gaps, strategy="danbooru")
        predict.assert_called_once()
        np.testing.assert_allclose(result, base)

    def test_hq_views_use_original_frame_and_calibrated_agreement(self):
        model = SimpleNamespace(yaw_profile=yaw_calibration.PROFILES["shared"], yaw_strength=20)
        raw = pn.angles_to_matrix_np([[15, 0, 0], [15, 0, -90]])
        extra = pn.angles_to_matrix_np([[15, 0, -84]])
        with patch.object(pn, "_predict_raw", side_effect=[
            (raw, np.array([1, 3])), *[(extra, np.array([2]))] * 3,
        ]) as predict:
            result, wobble, agreement = pn.predict(
                model, np.arange(2), "cpu", turn_deg=np.array([0, 90]), multiview="hq", for_fusion=True)
        expected = yaw_calibration.correct(raw, model.yaw_strength)
        np.testing.assert_allclose(agreement, pn.matrix_to_angles_np(expected))
        np.testing.assert_array_equal(result[0], expected[0])
        self.assertFalse(np.allclose(result[1], expected[1]))
        np.testing.assert_array_equal(wobble, [1, 3])
        calls = predict.call_args_list[1:]
        self.assertEqual(len(calls), 3)
        for call, turn, scale in zip(calls, [90, 105, 75], [.75, pn.NOMINAL, pn.NOMINAL]):
            np.testing.assert_array_equal(call.args[1], [1])
            np.testing.assert_allclose(call.args[6], [turn])
            self.assertEqual(call.args[7], scale)
        self.assertEqual([c.args[4] for c in calls], [2, 0, 0])

    def test_hq_leaves_upright_batch_untouched(self):
        base, gaps = readings([0, 18], [3, 2])
        with patch.object(pn, "_predict_raw") as predict:
            result = pn.refine_views(None, np.arange(2), "cpu", base, gaps, strategy="hq")
        predict.assert_not_called()
        np.testing.assert_array_equal(result, base)

    def test_library_checks_crop_identity_before_inference(self):
        with tempfile.TemporaryDirectory() as folder:
            data = Path(folder)
            (data / "crops").mkdir()
            np.save(data / "crops/real.npy", np.zeros((1, 2, 2, 3), np.uint8))
            index = dict(image=["1.jpg"], face=["0"], bbox=["0 0 10 10"], ok=[True])
            np.savez(data / "crops/real_index.npz", **index)
            with self.assertRaisesRegex(ValueError, "bbox"):
                fuse_pose.refine_library(data, dict(index, bbox=["1 0 10 10"]), None, "cpu", strategy="hq")

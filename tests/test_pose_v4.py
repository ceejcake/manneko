"""Small CPU regression tests. No model weights, artwork or GPU required."""
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from manneko import app
from manneko.pose import pose_fusion as pf
from manneko.pose import pose_v4 as v4


def solver(yaw=0., pitch=3., roll=0.):
    return dict(yaw=yaw, pitch=pitch, roll=roll, n_points=11, rel_error=.01,
                det_score=1., ambiguous=False)


class V4Tests(unittest.TestCase):
    def test_zero_yaw_and_wrap(self):
        result = pf.fuse_v4(solver(roll=179), (0, 0, -179), 0)
        self.assertEqual(result["source"], "both")
        self.assertAlmostEqual(result["gap"], 2)
        self.assertAlmostEqual(result["roll"], 179.4)
        self.assertGreaterEqual(result["conf"], 80)

    def test_fallbacks(self):
        self.assertIsNone(pf.fuse_v4(None, None, None))
        self.assertEqual(pf.fuse_v4(solver(), None, None)["source"], "solver")
        net = (80, 0, 0)
        for row in (None, solver(75), solver()):
            self.assertEqual(pf.fuse_v4(row, net, 3)["yaw"], 80)
        self.assertLess(pf.fuse_v4(solver(), net, 3)["conf"], 60)
        self.assertLess(pf.fuse_v4(None, net, 3, view_gap=40)["conf"],
                        pf.fuse_v4(None, net, 3)["conf"])
        self.assertIn("180°", pf.fuse_v4(None, net, 3, turns=np.int8(2))["reasons"][-1])

    def test_reviewed_profile_requires_exact_identity(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmp, patch.dict("os.environ", {"MANNEKO_IMAGES": tmp}):
            (Path(tmp) / "1.jpg").touch()
            key = ("1.jpg", "0", "1 2 3 4")
            poses = {key: dict(conf="53", yaw="72", det_score="0.99", n_points="11")}
            self.assertFalse(app.profile_references(Path(tmp), poses, []))
            self.assertFalse(app.profile_references(Path(tmp), poses, [], {("1.jpg", "0", "5 6 7 8")}))
            self.assertEqual(len(app.profile_references(Path(tmp), poses, [], {key})), 1)

    def test_keep_original_without_consensus(self):
        r = Rotation.from_euler("z", [[0], [90], [180], [270]], degrees=True).as_matrix()
        choice, support = v4.select_views(r[:, None], np.array([[20], [1], [1], [1]]))
        self.assertEqual(choice[0], 0)
        self.assertAlmostEqual(support[0], 90)

    def test_recover_and_restore_coordinates(self):
        # First face needs no extra work. The second face has an isolated 180 degree error.
        images = np.zeros((2, 8, 8, 3), dtype=np.uint8)
        images[1, 0, 0] = 255
        truth = Rotation.from_euler("YXZ", [-20, 10, 15], degrees=True).as_matrix()
        def fake(model, crops, device):
            if len(crops) == 2:
                return np.stack([np.eye(3), np.diag([-1., -1., 1.])]), np.array([1., 20.])
            corner = tuple(np.argwhere(crops[0, :, :, 0])[0])
            k = {(7, 0): 1, (7, 7): 2, (0, 7): 3}[corner]
            r = Rotation.from_euler("z", -90*k, degrees=True).as_matrix() @ truth
            return r[None], np.array([float(k)])
        with patch("manneko.pose.pose_net.predict", side_effect=fake) as predict:
            a, w, turns, support = v4.predict(None, images, "cpu", [solver(), None])
        self.assertEqual(predict.call_count, 4)
        np.testing.assert_allclose(a, [[0, 0, 0], [20, -10, 15]], atol=1e-4)
        self.assertEqual(turns.tolist(), [0, 1])
        self.assertEqual(w.tolist(), [1., 1.])
        self.assertTrue(np.isnan(support[0]))
        self.assertLess(support[1], 1e-4)

    def test_review_mix(self):
        items = [dict(id=i, artist="A", yaw=y, pitch=p, roll=r) for i, (y,p,r) in enumerate(
            [(0,35,0), (5,40,0), (0,-30,0), (80,0,0), (0,0,65), (0,0,0)])]
        self.assertEqual([r["id"] for r in app.balanced_review(items)], [0,2,3,4,5,1])


if __name__ == "__main__":
    unittest.main()

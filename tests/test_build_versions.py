"""The line under the site's logo names model versions by number, from deploy/manneko/model-versions.json."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from deploy.manneko import build

FILTER = {"trained": "2026-12-13", "labels": 910, "cutoff": 0.8, "min_head_px": 200}


class BuildVersionTest(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.final = self.dir / "final.csv"
        self.final.write_text("id,yaw\n1,0\n", encoding="utf8")
        self.table = self.dir / "results.csv"
        self.table.write_text("image,face,yaw\n1.jpg,0,0\n", encoding="utf8")
        self.registry = self.dir / "model-versions.json"
        self.registry.write_text(json.dumps({
            "pose model": [{"version": 1, "published": "2026-12-12",
                            "final_csv_sha256": hashlib.sha256(self.final.read_bytes()).hexdigest(),
                            "pose_table_sha256": hashlib.sha256(self.table.read_bytes()).hexdigest()}],
            "quality filter": [{"version": 1, "published": "2026-12-12"},
                               {"version": 2, "published": "2026-12-13", **FILTER}]}), encoding="utf8")

    def info(self, manifest, quality_pred=None):
        return build.build_info(manifest, final_csv=self.final, registry=self.registry, today="2026-12-20",
                                quality_pred=quality_pred or self.dir / "no_quality_pred.csv", pose_table=self.table)

    def test_known_models_keep_their_numbers(self):
        before = self.registry.read_text(encoding="utf8")
        self.assertEqual(self.info({"filter": FILTER}), ["Beta · pose model v1", "Quality filter v2 (910 labels)"])
        self.assertEqual(self.registry.read_text(encoding="utf8"), before)

    def test_new_models_get_the_next_number_and_are_recorded(self):
        self.final.write_text("id,yaw\n1,5\n", encoding="utf8")
        newer = {**FILTER, "trained": "2026-12-19", "labels": 1200}
        self.assertEqual(self.info({"filter": newer}), ["Beta · pose model v2", "Quality filter v3 (1,200 labels)"])
        saved = json.loads(self.registry.read_text(encoding="utf8"))
        self.assertEqual(saved["pose model"][-1]["version"], 2)
        self.assertEqual(saved["pose model"][-1]["published"], "2026-12-20")
        self.assertEqual(saved["quality filter"][-1], {"version": 3, "published": "2026-12-20", **newer})
        # A second build of the same models adds nothing.
        self.assertEqual(self.info({"filter": newer}), ["Beta · pose model v2", "Quality filter v3 (1,200 labels)"])
        self.assertEqual(len(json.loads(self.registry.read_text(encoding="utf8"))["pose model"]), 2)

    def test_an_unrecorded_filter_says_so(self):
        self.assertEqual(self.info({})[1], "Quality filter (unversioned)")

    def test_the_quality_model_is_numbered_with_its_rating_count(self):
        pred = self.dir / "quality_pred.csv"
        pred.write_text("file,face,bbox,overall\n1.jpg,0,1 2 3 4,0.9\n", encoding="utf8")
        pred.with_suffix(".json").write_text(json.dumps({"ratings": {"overall": 1007}}), encoding="utf8")
        self.assertEqual(self.info({"filter": FILTER}, pred)[2], "Quality model v1 (1,007 ratings)")
        self.assertEqual(self.info({"filter": FILTER}, pred)[2], "Quality model v1 (1,007 ratings)")
        pred.write_text("file,face,bbox,overall\n1.jpg,0,1 2 3 4,0.7\n", encoding="utf8")
        pred.with_suffix(".json").write_text(json.dumps({"ratings": {"overall": 1100}}), encoding="utf8")
        self.assertEqual(self.info({"filter": FILTER}, pred)[2], "Quality model v2 (1,100 ratings)")

    def test_new_angles_alone_are_a_new_pose_model(self):
        self.table.write_text("image,face,yaw\n1.jpg,0,7\n", encoding="utf8")
        self.assertEqual(self.info({"filter": FILTER})[0], "Beta · pose model v2")
        saved = json.loads(self.registry.read_text(encoding="utf8"))
        self.assertEqual(saved["pose model"][-1]["pose_table_sha256"],
                         hashlib.sha256(self.table.read_bytes()).hexdigest())

    def test_no_quality_model_means_no_line(self):
        self.assertEqual(len(self.info({"filter": FILTER})), 2)

    def test_the_shipped_registry_matches_the_published_pose_results(self):
        saved = json.loads(build.VERSIONS.read_text(encoding="utf8"))
        self.assertEqual([e["version"] for e in saved["pose model"]], [1, 2])
        self.assertEqual([e["version"] for e in saved["quality filter"]], [1, 2, 3])


if __name__ == "__main__":
    unittest.main()

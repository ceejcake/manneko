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
        self.registry = self.dir / "model-versions.json"
        self.registry.write_text(json.dumps({
            "pose model": [{"version": 1, "published": "2026-12-12",
                            "final_csv_sha256": hashlib.sha256(self.final.read_bytes()).hexdigest()}],
            "quality filter": [{"version": 1, "published": "2026-12-12"},
                               {"version": 2, "published": "2026-12-13", **FILTER}]}), encoding="utf8")

    def info(self, manifest):
        return build.build_info(manifest, final_csv=self.final, registry=self.registry, today="2026-12-20")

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

    def test_the_shipped_registry_matches_the_published_pose_results(self):
        saved = json.loads(build.VERSIONS.read_text(encoding="utf8"))
        self.assertEqual([e["version"] for e in saved["pose model"]], [1])
        self.assertEqual([e["version"] for e in saved["quality filter"]], [1, 2])


if __name__ == "__main__":
    unittest.main()

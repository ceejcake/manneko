r"""Run with .venv\Scripts\python.exe -m tests.test_portable. Never writes real labels."""
import json
import os
from pathlib import Path
import tempfile
import threading
from urllib.request import urlopen

from manneko import app
from manneko.export_portable import merge_jsonl


def main():
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_CACHE"] = str(app.ROOT / "hf_cache" / "hub")
    from anime_face_detector import create_detector

    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        src, dst = tmp / "src", tmp / "dst"
        src.write_text('{"a":2}')
        dst.write_text('{"a":1}')
        assert merge_jsonl(src, dst) == 1
        assert merge_jsonl(src, dst) == 0
        assert [json.loads(line)["a"] for line in dst.read_text().splitlines()] == [1, 2]

        app.LABEL_DIR = tmp / "labels"
        data = app.ROOT / "data"
        if (data / "pose_v2" / "results.csv").exists():
            # Combined solver + network table: every final.csv face keeps its place, and the
            # extra strongly turned faces are ones the combination is reasonably sure of.
            combined = app.RefLibrary(data).refs()
            base = [r["key"] for r in app.RefLibrary(data, fitted=False).refs()]
            assert [r["key"] for r in combined[:len(base)]] == base
            assert len({r["key"] for r in combined}) == len(combined)
            assert all(60 <= abs(r["yaw"]) <= 110 and r["confidence"] >= 55 for r in combined[len(base):])
            assert all(0 <= r["confidence"] <= 100 for r in combined)
            print("Combined references:", len(combined), "extra side views:", len(combined) - len(base))
        app.SOLVER_ONLY = True  # the rest checks the landmark-solver table, as with --solver-only
        library = app.RefLibrary(data)
        library.thumb_dir = tmp / "thumbs"
        queue = app.LabelQueue(data, app.LABEL_DIR)
        detector = create_detector("yolov3", device="cpu")
        service = app.PoseService(detector, json.loads((data / "template_fitted.json").read_text()), .3, .5, 3., weighted=True, robust=True)
        queue.library = library
        handler = app.make_handler(service, library, queue)
        with app.ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()

            def request(path, body=None):
                with urlopen(f"http://127.0.0.1:{server.server_port}/{path}", body, timeout=60) as response:
                    return response.read()

            try:
                for page in ("", "browse.html", "vendor/three/build/three.module.js",
                             "vendor/three/examples/jsm/controls/OrbitControls.js"):
                    assert request(page)
                refs = json.loads(request("api/refs"))["refs"]
                original = app.RefLibrary(data, fitted=False).refs()
                assert [r["key"] for r in refs if not r["profile_points"]] == [r["key"] for r in original]
                assert len({r["key"] for r in refs}) == len(refs)
                assert all(70 <= abs(r["yaw"]) <= 90 and r["fit_error"] <= .15
                           for r in refs if r["profile_points"])
                assert all(r["fitted"] or r == old for r, old in zip(refs, original))
                print("Fitted references:", sum(r["fitted"] for r in refs))
                for mode in ("random", "hard"):
                    batch = json.loads(request(f"api/queue?mode={mode}&n=1"))
                    assert len(batch["items"]) == 1
                indexed = {r["key"]: r for r in refs}
                for mode in ("uncertain", "clear"):
                    review = json.loads(request(f"api/queue?mode={mode}&n=10"))
                    for item in review["items"]:
                        r = indexed[item["key"]]
                        assert r["confidence"] < 60
                        assert mode != "clear" or r["detail"] in ("medium", "high")
                if review["items"]:
                    key = review["items"][0]["key"]
                    for hide in (True, False):
                        request("api/visibility", json.dumps(dict(key=key, hidden=hide)).encode())
                        picks = json.loads(request("api/queue?mode=clear&n=1"))["items"]
                        assert (not picks or picks[0]["key"] != key) == hide
                ref = refs[0]
                assert request(f"thumb/{ref['key']}.jpg").startswith(b"\xff\xd8")
                raw = request(f"image/{ref['id']}")
                result = json.loads(request("api/estimate", raw))
                assert result["faces"][0]["robust"]
                assert result["faces"][0]["weights"]
                pose = result["faces"][0]["pose"]
                label = {k: pose[k] for k in ("yaw", "pitch", "roll")}
                payload = dict(sha1=result["sha1"], face=0, label=label)
                assert json.loads(request("api/label", json.dumps(payload).encode()))["count"] == 1
                assert json.loads((app.LABEL_DIR / "labels.jsonl").read_text(encoding="utf8"))["weighted"]
                key = ref["key"]
                assert json.loads(request("api/feedback"))["edits"] == {}
                for value in ("good", "poor", "clear", "acceptable"):
                    request("api/quality", json.dumps(dict(key=key, rating=value)).encode())
                    feedback = json.loads(request("api/feedback"))
                    assert feedback["quality"] == ({} if value == "clear" else {key: value})
                    assert feedback["edits"] == {}
                for score in ("poor", "good", "clear"):
                    request("api/aspects", json.dumps(dict(key=key, aspect="construction", score=score)).encode())
                request("api/aspects", json.dumps(dict(key=key, aspect="proportions", score="fair")).encode())
                assert json.loads(request("api/aspects")) == {key: {"proportions": "fair"}}
                assert json.loads(request("api/feedback"))["quality"] == {key: "acceptable"}
                direct = json.loads(request("api/review/" + key))
                assert direct["quality"] == "acceptable"
                payload.update(source={k: direct[k] for k in ("id", "key", "mode", "face")},
                               bbox=result["faces"][0]["bbox"])
                service._uploads.clear()  # simulate restart during a direct review
                for pitch, confidence in ((12, 3), (-7, 10), (-7, None)):
                    payload["human_confidence"] = confidence
                    payload["label"]["pitch"] = pitch
                    request("api/label", json.dumps(payload).encode())
                    assert json.loads(request("api/feedback"))["edits"][key]["pitch"] == pitch
                    saved = json.loads(request("api/review/" + key))
                    assert saved["correction"]["pitch"] == pitch
                    assert saved["human_confidence"] == confidence
                from manneko.eval.eval_labels import feedback_weight
                assert feedback_weight({}) == feedback_weight({"human_confidence": None}) == .5
                assert feedback_weight({"human_confidence": 10}) == 1
                for invalid in (0, 11, True, 3.2):
                    try:
                        service.save_label(dict(payload, human_confidence=invalid))
                    except ValueError:
                        continue
                    raise AssertionError("Invalid confidence was accepted")
                assert not app.same_face([0, 0, 5, 5], [10, 10, 20, 20])
                assert not app.valid_angles(dict(yaw=0, pitch=99, roll=0))
                print(len(refs), "references", batch["stats"], label)
            finally:
                server.shutdown()
                thread.join()


if __name__ == "__main__":
    main()


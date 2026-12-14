"""Compare both templates on the same saved random-queue images, without training."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
from manneko.pose import estimate_pose as ep
from manneko import ROOT

AXES = ("yaw", "pitch", "roll")


def iou(a, b):
    def area(box):
        return max(0, box[2]-box[0]) * max(0, box[3]-box[1])
    overlap = area([max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])])
    return overlap / max(1, area(a) + area(b) - overlap)


def feedback_weight(row):
    """Unrated labels keep a neutral weight. A 10 carries twice that weight."""
    score = row.get("human_confidence")
    return score / 10 if type(score) is int and 1 <= score <= 10 else .5


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reviews", action="store_true", help="development reviews only, excluding random test faces")
    args = parser.parse_args()
    os.environ["HF_HUB_CACHE"] = str(ROOT / "hf_cache/hub")
    os.environ["HF_HUB_OFFLINE"] = "1"
    import torch
    from anime_face_detector import create_detector
    torch.set_num_threads(min(4, torch.get_num_threads()))
    detector = create_detector("yolov3", device="cpu")
    templates = [ep.DEFAULT_TEMPLATE, json.loads((ROOT / "data/template_fitted.json").read_text())]
    labels, reserved = {}, set()
    for line in (ROOT / "labels/labels.jsonl").read_text(encoding="utf8").splitlines():
        if line.strip():
            row = json.loads(line)
            source = row.get("source", {})
            mode = source.get("mode")
            if mode == "random":
                reserved.add(source["key"])
                if not args.reviews:
                    labels[source["key"]] = row
            elif args.reviews and mode in ("clear", "uncertain", "direct", "hard"):
                labels[source["key"]] = row
    if args.reviews:
        labels = {k: v for k,v in labels.items() if k not in reserved}
    weights = []
    errors = []
    for row in labels.values():
        img = ep.read_image(ROOT / "labels" / row["image"])
        if img is None:
            continue
        faces = [f for f in detector(img) if iou(f["bbox"], row["bbox"]) > .5]
        if len(faces) != 1:
            continue
        pts = ep.semantic_points(faces[0]["keypoints"], .3)
        K = ep.camera_matrix(img.shape[1], img.shape[0], 3.)
        poses = [ep.solve_pose(pts, t, K) for t in templates]
        poses.append(ep.solve_pose(pts, templates[1], K, weighted=True))
        poses.append(ep.solve_pose(pts, templates[1], K, robust=True))
        poses.append(ep.solve_pose(pts, templates[1], K, weighted=True, robust=True))
        poses.append(ep.solve_pose(pts, templates[1], K, adaptive=True))
        if all(poses):
            weights.append(feedback_weight(row))
            errors.append([[abs((p[k]-row["label"][k]+180)%360-180) for k in AXES] for p in poses])
    cohort = "development reviews" if args.reviews else "random labels"
    print(f"Matched {len(errors)}/{len(labels)} {cohort}. Mean absolute degrees by", AXES)
    if not errors:
        raise SystemExit("No paired estimates")
    for name, e in zip(("original", "fitted", "fitted-weighted", "robust", "weighted-robust", "adaptive"), np.array(errors).transpose(1, 0, 2)):
        print(name, e.mean(0).round(2), "confidence-weighted", np.average(e, axis=0, weights=weights).round(2), "errors over 20 degrees", (e > 20).sum(0))


if __name__ == "__main__":
    main()

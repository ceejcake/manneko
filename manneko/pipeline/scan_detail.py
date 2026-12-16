"""Measure visible face resolution, local edge detail and sharpness on the library images."""
from concurrent.futures import ThreadPoolExecutor
import csv
from collections import defaultdict
from pathlib import Path
import cv2
import numpy as np

from manneko import ROOT

DATA = ROOT / "data"


def measure(job):
    data, name, boxes = job
    path = data / "images" / name
    if not path.is_file():
        return []
    img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return []
    h, w = img.shape
    out = []
    for box in boxes:
        x, y, right, bottom = (round(float(v)) for v in box.split())
        crop = img[max(0,y):max(0,min(bottom,h)), max(0,x):max(0,min(right,w))]
        if not crop.size:
            continue
        pixels = min(crop.shape)
        share = 100 * crop.size / img.size
        small = cv2.resize(crop, (128, 128), interpolation=cv2.INTER_AREA if pixels >= 128 else cv2.INTER_LINEAR)
        # Detail proxy at fixed viewing scale. Cap extreme edges to limit isolated lines.
        edge = cv2.Laplacian(small, cv2.CV_32F)
        detail = np.minimum(np.abs(edge), 60).mean()
        out.append((name, box, pixels, round(share, 2), round(float(detail), 2), sharpness(crop)))
    return out


def sharpness(crop) -> float:
    """Variance of the Laplacian with the face scaled to 256 px: low for soft, upscaled or
    smeared faces whatever their size. Under BLUR_FLOOR (app.py) a face is hidden."""
    size = 256
    c = cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA if crop.shape[0] > size else cv2.INTER_CUBIC)
    return round(float(cv2.Laplacian(c.astype(np.float32), cv2.CV_32F).var()), 1)


def main(data=DATA):
    cv2.setNumThreads(1)
    jobs = defaultdict(set)
    for source in (data / "pose/results.csv", data / "pose_fitted/results.csv", data / "final.csv"):
        if source.exists():
            with source.open(encoding="utf8") as fh:
                for r in csv.DictReader(fh):
                    name = r.get("image") or r.get("file")
                    if name and Path(name).name == name and len(r["bbox"].split()) == 4:
                        jobs[name].add(r["bbox"])
    target = data / "face_detail.csv"
    tmp = target.with_suffix(".tmp")
    with ThreadPoolExecutor(max_workers=6) as pool, tmp.open("w", newline="", encoding="utf8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["file", "bbox", "pixels", "share", "detail", "sharpness"])
        for i, rows in enumerate(pool.map(measure, ((data, k, v) for k, v in jobs.items())), 1):
            writer.writerows(rows)
            if i % 5000 == 0:
                print(i, flush=True)
    tmp.replace(target)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=DATA)
    main(ap.parse_args().data)

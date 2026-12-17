"""Score blind repeat labels: how far two labels of one face differ, next to model error.

    python -m manneko.eval.eval_repeats
    python -m manneko.eval.eval_repeats --library data_hq=labels_hq --library data=labels

Repeats come from the review page's "Blind repeat" queue (<labels>/repeats.jsonl). Every error
is the shortest 3D rotation between two poses, on the same faces throughout: first label
against repeat, then each saved pose table against both labels. A table is skipped when a
library does not have it.
"""

import argparse
import csv
from pathlib import Path

import numpy as np

from manneko import ROOT
from manneko.pose import repeats
from manneko.pose import yaw_calibration as cal

AXES = repeats.AXES
# Saved tables to compare, by the kind of library: the v2 angles and the preview
# docs/pose-improvements.md recommends for it (danbooru-multi, hq-adaptive). Each name is one
# line of the report across the libraries. Once a preview is promoted (fuse_pose --promote),
# pose_v2/results.csv is that preview and the v2 angles are the table kept beside it.
TABLES = {
    "danbooru": [("original v2", "pose_v2", "results_before-danbooru-multi.csv"),
                 ("recommended preview", cal.PROFILES["danbooru-multi"].folder, None)],
    "hq": [("original v2", "pose_v2", "results_before-hq-adaptive.csv"),
           ("recommended preview", cal.PROFILES["hq-adaptive"].folder, None)],
}


def read_table(path):
    """{(image stem, face): angles} of a saved pose table (as eval_views.read_table)."""
    angles = {}
    if not path.is_file():
        return None
    with path.open(encoding="utf8") as fh:
        for row in csv.DictReader(fh):
            if row.get("yaw"):
                angles[Path(row["image"]).stem, int(row["face"])] = {k: float(row[k]) for k in AXES}
    return angles


def describe(errors):
    e = np.asarray(errors, dtype=float)
    return (f"mean {e.mean():.2f}, median {np.median(e):.2f}, within 10 deg {int((e <= 10).sum())}/{len(e)}, "
            f"largest {e.max():.1f}")


def axis_line(gaps):
    return ", ".join(f"{k} {np.mean([g[k] for g in gaps]):.2f}" for k in AXES)


def midpoint(a, b):
    """The pose halfway between two labels, as angles: a steadier target than either alone."""
    from scipy.spatial.transform import Rotation, Slerp
    pair = Rotation.from_matrix(np.stack([repeats.rotation(a), repeats.rotation(b)]))
    half = Slerp([0, 1], pair)(0.5).as_matrix()
    yaw, pitch, roll = repeats.ep.rotation_to_angles(half)
    return {"yaw": yaw, "pitch": pitch, "roll": roll}


def three_way(first, repeat, model):
    """Root-mean-square error of each of three readings of the same faces, from their pairwise
    distances alone (the three-cornered hat): no reading is taken as the truth. Exact when the
    three errors are independent. Two readings that share error (a first label that started
    from an estimate, and a model like that estimate) both come out too low, the third too high.
    """
    ab, am, bm = (np.mean(np.square([repeats.rotation_error(x, y) for x, y in zip(*pair)]))
                  for pair in ((first, repeat), (first, model), (repeat, model)))
    return tuple(float(np.sqrt(max(0.0, v / 2))) for v in (ab + am - bm, ab + bm - am, am + bm - ab))


def report(title, rows, tables):
    """rows: repeat records with first_label and label. tables: [(name, {key: angles})]."""
    if not rows:
        return
    human = [repeats.rotation_error(r["first_label"], r["label"]) for r in rows]
    print(f"\n{title} (n={len(rows)})")
    print(f"  first label vs repeat:    {describe(human)}")
    print(f"    mean per angle:         {axis_line([repeats.axis_gaps(r['first_label'], r['label']) for r in rows])}")
    given = [r for r in rows if r.get("start") == "roll"]
    if given:
        # Those repeats began upright from the estimated roll: only their yaw and pitch are blind.
        blind = [repeats.axis_gaps(r["first_label"], r["label"])["roll"] for r in rows if r.get("start") != "roll"]
        print(f"    roll was given for {len(given)} of {len(rows)}"
              + (f"; roll judged from nothing: mean {np.mean(blind):.2f} (n={len(blind)})" if blind else ""))
    for name, table in tables:
        hits = [(r, table[key]) for r in rows
                if (key := (Path(r["filename"] or "").stem, int(r["face"] or 0))) in table]
        if not hits:
            continue
        note = "" if len(hits) == len(rows) else f" ({len(hits)} of {len(rows)} faces in the table)"
        for label, target in (("first label", lambda r: r["first_label"]), ("repeat", lambda r: r["label"]),
                              ("their midpoint", lambda r: midpoint(r["first_label"], r["label"]))):
            errors = [repeats.rotation_error(target(r), pose) for r, pose in hits]
            print(f"  {name} vs {label + ':':<16}{describe(errors)}{note}")
        print(f"    mean per angle vs repeat: {axis_line([repeats.axis_gaps(r['label'], p) for r, p in hits])}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--library", action="append", metavar="DATA=LABELS",
                    help="a library to score (repeatable). Default: data_hq=labels_hq and data=labels")
    args = ap.parse_args(argv)
    pairs = args.library or [f"{ROOT / 'data_hq'}={ROOT / 'labels_hq'}", f"{ROOT / 'data'}={ROOT / 'labels'}"]
    rows, unsure, tables = [], [], {}
    for pair in pairs:
        data, _, labels = pair.partition("=")
        if not labels:
            ap.error(f"--library expects DATA=LABELS, got {pair!r}")
        lib = repeats.Library(Path(labels).resolve().name, Path(data), Path(labels))
        scored, cannot = repeats.pairs(lib)
        rows += scored
        unsure += cannot
        kind = "hq" if (lib.data / "sources.csv").exists() else "danbooru"
        for name, folder, kept in TABLES[kind]:
            path = lib.data / folder / (kept or "results.csv")
            table = read_table(path if path.is_file() else lib.data / folder / "results.csv")
            if table is not None:
                tables.setdefault(name, {}).update(table)
    if not rows and not unsure:
        raise SystemExit("No blind repeats yet. Open train.html?queue=repeat on the app.")
    print(f"{len(rows)} repeats with a pose, {len(unsure)} answered cannot tell"
          + (f" ({', '.join(sorted(r['origin'] + ' ' + r['set'] for r in unsure))})" if unsure else ""))
    if not rows:
        return
    tables = list(tables.items())
    report("All", rows, tables)
    for field in ("origin", "set"):
        for value in sorted({r[field] for r in rows}):
            report(value, [r for r in rows if r[field] == value], tables)

    human = np.array([repeats.rotation_error(r["first_label"], r["label"]) for r in rows])
    print("\nReading these numbers")
    print(f"  Two labels of one face differ by {human.mean():.2f} deg on average. If both carry the same independent\n"
          f"  noise, a model with the true pose would still score about {human.mean() / np.sqrt(2):.2f} deg against one label.")
    # The two labels are not equally good: the repeat started from nothing. Let the model be a
    # third reading and split the disagreement between the three.
    for name, table in tables:
        hits = [(r, table[key]) for r in rows
                if (key := (Path(r["filename"] or "").stem, int(r["face"] or 0))) in table]
        if len(hits) >= 8:
            a, b, m = three_way([r["first_label"] for r, _ in hits], [r["label"] for r, _ in hits], [p for _, p in hits])
            print(f"  Split three ways with {name} (rms deg, n={len(hits)}): first label {a:.2f}, blind repeat {b:.2f}, "
                  f"{name} {m:.2f}.")
    if tables:
        print("    The first label started from an estimate, so it shares error with the model: read the first-label\n"
              "    and model figures as lower bounds and the blind repeat's as an upper bound.")
    turn = [(abs(r["first_label"]["yaw"]), abs(r["label"]["yaw"])) for r in rows]
    less = sum(b < a for a, b in turn)
    print(f"  Blind repeats are turned less far: mean |yaw| {np.mean([b for _, b in turn]):.1f} deg against "
          f"{np.mean([a for a, _ in turn]):.1f} for the first label (smaller on {less} of {len(turn)}).")
    by_start = {s: [e for r, e in zip(rows, human) if (r.get("start") == "roll") == (s == "roll")]
                for s in ("frontal", "roll")}
    if all(by_start.values()):
        print(f"  Started from nothing: {np.mean(by_start['frontal']):.2f} deg from the first label "
              f"(n={len(by_start['frontal'])}); started upright from the estimated roll: "
              f"{np.mean(by_start['roll']):.2f} deg (n={len(by_start['roll'])}).")
    rated = [(r["human_confidence"], e) for r, e in zip(rows, human) if r.get("human_confidence")]
    if len(rated) >= 8:
        sure = [e for c, e in rated if c >= 7]
        unsure_e = [e for c, e in rated if c < 7]
        if sure and unsure_e:
            print(f"  Repeat confidence 7-10: {np.mean(sure):.2f} deg from the first label (n={len(sure)}); "
                  f"1-6: {np.mean(unsure_e):.2f} deg (n={len(unsure_e)}).")
    # The first label started from an estimate; the repeat started frontal. A first label that
    # sits much closer to that estimate than the repeat does was pulled toward it.
    started = [r for r in rows if repeats.valid_angles(r.get("first_predicted"))]
    if started:
        near = np.mean([repeats.rotation_error(r["first_predicted"], r["first_label"]) for r in started])
        far = np.mean([repeats.rotation_error(r["first_predicted"], r["label"]) for r in started])
        print(f"  Distance from the estimate the first label started on (n={len(started)}): "
              f"first label {near:.2f} deg, blind repeat {far:.2f} deg.")


if __name__ == "__main__":
    main()

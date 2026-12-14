"""Try fusion constants on the saved eval set (tools/scratch/fusion_eval.npy from eval_fusion.py)."""
import sys, itertools, numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2]))
from manneko.pose import pose_fusion as pf
data = np.load("tools/scratch/fusion_eval.npy", allow_pickle=True)
def run(group, sub=None, **kw):
    e = []
    for g, truth, s, n, gap, m in data:
        if g != group or (sub and not sub(m, truth)): continue
        f = pf.fuse(s, n, gap, **kw); e.append(pf.gap_deg((f["yaw"], f["pitch"], f["roll"]), truth))
    e = np.array(e); return e.mean(), np.median(e), np.mean(e > 15) * 100
fmt = lambda t: f"{t[0]:5.1f}/{t[1]:4.1f}/{t[2]:3.0f}%"
easy = lambda m, t: abs(t[0]) <= 45 and abs(t[1]) <= 30
print("agree  w(yaw,pitch,roll) |  human all    human edited  human random | heldout all  heldout easy   (mean/median/>15)")
rows = []
for agree in (15, 20, 25, 30):
    for wy, wp, wr in itertools.product((0.3, 0.5, 0.7), (0.3, 0.5, 0.7, 1.0), (0.2, 0.5)):
        kw = dict(agree=agree, net_weight=(wy, wp, wr))
        r = [run("human", **kw), run("human", lambda m, t: m["edited"], **kw), run("human", lambda m, t: m["mode"] == "random", **kw),
             run("render-heldout", **kw), run("render-heldout", easy, **kw)]
        rows.append((agree, (wy, wp, wr), r))
# rank by the sum of mean errors on human-all and heldout-all (both matter)
rows.sort(key=lambda x: x[2][0][0] + x[2][3][0])
for agree, w, r in rows[:12] + rows[-3:]:
    print(f"{agree:5d}  {str(w):18s}| " + "  ".join(fmt(x) for x in r[:3]) + " | " + "  ".join(fmt(x) for x in r[3:]))
print("net only:", fmt(run("human", agree=0)), fmt(run("human", lambda m, t: m["edited"], agree=0)), fmt(run("render-heldout", agree=0)))

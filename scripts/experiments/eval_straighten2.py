"""Pick when straightening should apply (minimum tilt, rounds). Run with .venv-gpu."""
import math, sys
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from manneko.pose import pose_net as pn
from manneko.pose import pose_fusion as pf
dev = "cuda:0"; model = pn.load_model("pose_net", dev)
crops, items = pn.load_human(); truth = np.array([it["truth"] for it in items]); roll = np.abs(truth[:, 2])
err = lambda rots, t: np.array([pf.gap_deg(tuple(a), tuple(b)) for a, b in zip(pn.matrix_to_angles_np(rots), t)])
grids = [np.load(f"data/crops/grid_{n}.npz") for n in pn.HOLDOUT_MODELS]
gc = np.concatenate([z["crops"] for z in grids]); gt = np.concatenate([z["angles"] for z in grids]); gr = np.abs(gt[:, 2])
keep = gr == 0; c0 = torch.from_numpy(gc[keep]).to(dev); g0 = torch.from_numpy(pn.angles_to_matrix_np(gt[keep])).to(dev)
def turned(deg):
    n = len(c0); th = torch.full((n,), math.radians(deg), device=dev)
    x = F.grid_sample(c0.permute(0, 3, 1, 2).float(), pn.view_grid(n, dev, th, torch.ones(n, device=dev)), padding_mode="border", align_corners=False)
    return F.interpolate(x, size=256, mode="bilinear").permute(0, 2, 3, 1).clamp(0, 255).to(torch.uint8).cpu().numpy(), torch.bmm(pn.roll_matrix(th), g0).float()
T = {d: turned(d) for d in (30, 60, 90)}
print("min tilt rounds | human all  roll<15  roll>=15 | renders level  rolled | turned 30   60   90")
for mt, k in ((0, 0), (8, 1), (8, 2)):
    kw = dict(straighten=k, min_tilt=mt)
    h = err(pn.predict(model, crops, dev, **kw)[0], truth); g = err(pn.predict(model, gc, dev, **kw)[0], gt)
    t = [torch.rad2deg(pn.geodesic(torch.from_numpy(pn.predict(model, x, dev, **kw)[0]).to(dev).float(), w)).mean().item() for x, w in T.values()]
    print(f"{mt:8d} {k:6d} | {h.mean():9.1f} {h[roll < 15].mean():8.1f} {h[roll >= 15].mean():9.1f} | {g[gr == 0].mean():13.1f} {g[gr > 0].mean():7.1f} | {t[0]:9.1f} {t[1]:5.1f} {t[2]:5.1f}")

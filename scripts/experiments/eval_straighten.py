"""Does turning a tilted head upright before measuring help the network? (run with .venv-gpu)"""
import math, sys
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from manneko.pose import pose_net as pn
from manneko.pose import pose_fusion as pf
dev = "cuda:0"; model = pn.load_model("pose_net", dev)
crops, items = pn.load_human()
truth = np.array([it["truth"] for it in items])
err = lambda rots, t=truth: np.array([pf.gap_deg(tuple(a), tuple(b)) for a, b in zip(pn.matrix_to_angles_np(rots), t)])
res = {k: pn.predict(model, crops, dev, straighten=k) for k in (0, 1, 2, 3)}
roll = np.abs(truth[:, 2]); new = np.array([it["i"] >= 80 for it in items])
print("human labels, network only (mean rotation error):")
for name, m in (("all", roll >= 0), ("first 80", ~new), ("26 new hard", new), ("|roll| < 15", roll < 15), ("|roll| 15-30", (roll >= 15) & (roll < 30)), ("|roll| >= 30", roll >= 30)):
    print(f"  {name:13s} n={m.sum():3d}  " + "  ".join(f"rounds {k}: {err(res[k][0])[m].mean():5.1f}" for k in res))
for name in pn.HOLDOUT_MODELS:
    z = np.load(f"data/crops/grid_{name}.npz"); t = z["angles"]; r = np.abs(t[:, 2])
    e = {k: err(pn.predict(model, z["crops"], dev, straighten=k)[0], t) for k in (0, 2)}
    print(f"{name}: level frames (n={(r==0).sum()}): {e[0][r==0].mean():.1f} -> {e[2][r==0].mean():.1f};  rolled frames (n={(r>0).sum()}): {e[0][r>0].mean():.1f} -> {e[2][r>0].mean():.1f}")
z = np.load("data/crops/grid_AvatarSample_C.npz"); keep = np.abs(z["angles"][:, 2]) == 0
crops0 = torch.from_numpy(z["crops"][keep]).to(dev); gt = torch.from_numpy(pn.angles_to_matrix_np(z["angles"][keep])).to(dev)
for deg in (45, 90, 135, 180):
    n = len(crops0); th = torch.full((n,), math.radians(deg), device=dev)
    x = F.grid_sample(crops0.permute(0, 3, 1, 2).float(), pn.view_grid(n, dev, th, torch.ones(n, device=dev)), padding_mode="border", align_corners=False)
    x = F.interpolate(x, size=256, mode="bilinear").permute(0, 2, 3, 1).clamp(0, 255).to(torch.uint8).cpu().numpy()
    want = torch.bmm(pn.roll_matrix(th), gt).float()
    line = []
    for k in (0, 2, 3):
        g = torch.rad2deg(pn.geodesic(torch.from_numpy(pn.predict(model, x, dev, straighten=k)[0]).to(dev).float(), want)).cpu().numpy()
        line.append(f"rounds {k}: mean {g.mean():5.1f}, over 30: {np.mean(g > 30) * 100:3.0f}%")
    print(f"renders turned {deg:3d} deg:  " + "   ".join(line))

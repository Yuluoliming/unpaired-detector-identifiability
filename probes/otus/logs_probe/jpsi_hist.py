import sys
from pathlib import Path
import numpy as np, torch
REPO = Path(".").resolve()
for d in ("scripts","scripts_joint","scripts_sota","C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_joint/upsilon","C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts/paired"):
    sys.path.insert(0, str(REPO/d))
import structured_width_ladder as ladder
model, ck, cfg = ladder.load_frozen_model("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/Run_A_inDomainCalib/best_model.pt", torch.device("cpu"))
model.eval()
res = ladder.resolve_joint_config(cfg)
arrays,_,_,_ = ladder.load_joint_regions(res, num_samples=None, use_cache=True, log=lambda m: None)
x = ladder.mass8(np.asarray(arrays["jpsi"]["x_test"],dtype=np.float64))
lo,hi = 3.0369, 3.1569
x = x[(x>=lo)&(x<=hi)]
print("J/psi x mass window: n", len(x), "min/max", x.min(), x.max())
print("quantiles:", np.round(np.quantile(x,[0.01,0.05,0.16,0.5,0.84,0.95,0.99]),4))
counts, edges = np.histogram(x, bins=24)
print("bin counts:", counts.tolist())
print("bin edges:", np.round(edges,4).tolist())
print("total", counts.sum())
# fraction in |m-3.0969|<0.05
print("fraction |m-m0|<50MeV:", np.mean(np.abs(x-3.0969)<0.05), " <30MeV:", np.mean(np.abs(x-3.0969)<0.03), " <60MeV:", np.mean(np.abs(x-3.0969)<0.06))

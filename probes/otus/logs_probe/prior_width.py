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
def rhw(v):
    q16,q84=np.quantile(v,[0.16,0.84]); return float((q84-q16)/2)
for region in ("jpsi","z"):
    x = ladder.mass8(np.asarray(arrays[region]["x_test"],dtype=np.float64))
    z = ladder.mass8(np.asarray(arrays[region]["z_test"],dtype=np.float64))
    print(region, "x: n", len(x), "mean", round(x.mean(),4), "std", round(x.std(),4), "robust", round(rhw(x),4),
          "| z: n", len(z), "mean", round(z.mean(),4), "std", round(z.std(),4), "robust", round(rhw(z),4))
    print("   x quantiles:", np.round(np.quantile(x,[0.01,0.16,0.5,0.84,0.99]),4), " z quantiles:", np.round(np.quantile(z,[0.01,0.16,0.5,0.84,0.99]),4))
    print("   required std:", round(np.sqrt(max(np.var(x)-np.var(z),0)),4), " required robust:", round(np.sqrt(max(rhw(x)**2-rhw(z)**2,0)),4))

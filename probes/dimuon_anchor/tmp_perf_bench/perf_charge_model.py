
import sys
from pathlib import Path
import numpy as np
ROOT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\archive\dimuon_anchor\tmp_stages\tut_stage")
sys.path.insert(0, str(ROOT / "src"))
from dimuon_anchor.api import load_response
m = load_response(device="cpu")
pt = np.array([4.0, 8.0, 15.0, 25.0, 40.0])
for eta in (0.2, 1.5, 2.2):
    e = np.full_like(pt, eta)
    qp = np.ones_like(pt); qm = -np.ones_like(pt)
    sp = m.params(pt, e, qp)["core_sigma"]
    sm = m.params(pt, e, qm)["core_sigma"]
    print("eta", eta)
    print("  a sigma + :", np.round(sp[:,0],4), " - :", np.round(sm[:,0],4))
    print("  b sigma + :", np.round(sp[:,1],5), " - :", np.round(sm[:,1],5))
    print("  c sigma + :", np.round(sp[:,2],5), " - :", np.round(sm[:,2],5))
    # full mixture scale (weights): tail weight per charge
    wp = m.params(pt, e, qp)["weights"]; wm = m.params(pt, e, qm)["weights"]
    print("  weights + :", np.round(wp,3).tolist())
    print("  weights - :", np.round(wm,3).tolist())

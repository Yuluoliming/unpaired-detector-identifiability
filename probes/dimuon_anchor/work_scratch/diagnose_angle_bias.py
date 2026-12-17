"""The per-muon angles carry an unconstrained common offset.

Running the response 20k times on ONE fixed muon gives

    dpt/pt   median -0.53%      68% [-1.43%, +0.37%]
    deta     median -25.3 mrad  68% width 0.2 mrad
    dphi     median -31.8 mrad  68% width 0.3 mrad

A 25 mrad mean shift with a 0.2 mrad spread is a BIAS, not a resolution. It is the
Fisher direction the mass cannot see: a common boost of both muons changes the pair
rapidity, and a common rotation changes the azimuth, but neither changes the invariant
mass to first order. The model is therefore free to place such an offset, and it did.

The question for a user is whether it matters. It does not for the mass, which is what
the calibration constrains; it does for any analysis that uses the individual muon
angles.
"""
import sys
import warnings

import numpy as np

sys.path.insert(0, "code")
from ml.fastsim import FastSimulator  # noqa: E402

fs = FastSimulator(strict=False)
n = 20_000

print("single muon, repeated")
for pt, eta, phi, q in ((12.0, 0.8, 0.3, 1.0), (12.0, 0.8, 0.3, -1.0),
                        (12.0, -0.8, 0.3, 1.0), (30.0, 0.8, 0.3, 1.0)):
    r = fs.reco_from_truth(np.full(n, pt), np.full(n, eta),
                           np.full(n, phi), np.full(n, q))
    print(f"  pt={pt:4.0f} eta={eta:+.1f} q={q:+.0f}  "
          f"dpt/pt {(r['pt']/pt-1).mean()*100:+.3f}%  "
          f"deta {(r['eta']-eta).mean()*1e3:+.2f} mrad  "
          f"dphi {(r['phi']-phi).mean()*1e3:+.2f} mrad")

print("\ndoes the offset survive into the pair mass?")
# a pair whose truth mass is exactly M0 by construction
from otus_core import RESONANCES, rebuild_at_mass_4vec  # noqa: E402
M0 = RESONANCES["jpsi"].mass
pt1 = np.array([12.0]); eta1 = np.array([0.8]); phi1 = np.array([0.3])
pt2 = np.array([9.0]); eta2 = np.array([-0.5]); phi2 = np.array([-2.5])
t1, t2 = rebuild_at_mass_4vec(pt1, eta1, phi1, pt2, eta2, phi2, M0)
def kin(mu):
    px = np.asarray(mu["px"], float); py = np.asarray(mu["py"], float)
    pz = np.asarray(mu["pz"], float); pt = np.hypot(px, py)
    return pt, np.arcsinh(pz / np.maximum(pt, 1e-12)), np.arctan2(py, px)
k1, k2 = kin(t1), kin(t2)
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    out = fs.pair(k1[0], k1[1], k1[2], np.array([1.0]),
                  k2[0], k2[1], k2[2], np.array([-1.0]))
print(f"  truth mass {M0:.5f}   reco mass {out['m'][0]:.5f}   "
      f"shift {out['m'][0]-M0:+.5f} GeV")
print("  -> the common offset largely cancels in the mass, which is why the closure "
      "never saw it")

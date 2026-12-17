"""Mean muon energy loss across the CMS tracker from quoted inputs (see NOTE.md).

Inputs (all verified quotations in sources.json):
  thickness t in X0 (original detector): 0.4 at eta=0, 2.0 at |eta|=1.4   [tau2015_X0, ele2015_X0]
  X0 in g/cm2 (PDG): Si 21.82, Al 24.01, Cu 12.86                        [pdg_*_X0]
  total mean muon dE/dx in MeV cm2/g at T=10 GeV (p=10.11) and 45 GeV (p=45.11)  [pdg_mu_*]
"""
import math

X0 = {"Si": 21.82, "Al": 24.01, "Cu": 12.86}
DEDX = {"Si": {10: 2.199, 45: 2.506}, "Al": {10: 2.117, 45: 2.407}, "Cu": {10: 1.926, 45: 2.309}}
T = {"eta=0": (0.4, 0.0), "|eta|=1.4": (2.0, 1.4)}

print("material  thickness  X0[g/cm2]  g/cm2   E[GeV]  dE/dx   dE[MeV]  dE/cosh(eta)[MeV]  10%[MeV]  10%/cosh[MeV]")
for mat in ("Si", "Al", "Cu"):
    for loc, (t, eta) in T.items():
        gcm2 = t * X0[mat]
        for E in (10, 45):
            d = DEDX[mat][E] * gcm2
            c = math.cosh(eta)
            print("%-8s %-10s %5.2f %9.2f %8.2f %6d %7.3f %9.2f %10.2f %14.2f %9.2f"
                  % (mat, loc, t, X0[mat], gcm2, E, DEDX[mat][E], d, d / c, 0.1 * d, 0.1 * d / c))
print("cosh(1.4) = %.3f" % math.cosh(1.4))

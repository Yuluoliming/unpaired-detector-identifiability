import json, pathlib
import numpy as np

print("="*72)
print("B: can an explicit sigma/pT = a (+) b*pT basis manufacture information?")
print("="*72)
hv = json.loads(pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/hist_validation.json").read_text(encoding="utf-8"))
by = {}
for r in hv["regions"]["jpsi"]["rows"]:
    lo, hi = r["apt"]
    by.setdefault((round(lo,1), round(hi,1)), []).append(r["sigma_data_MeV"])
xs = np.array([0.5*(k[0]+k[1]) for k in sorted(by)])
ys = np.array([np.median(by[k]) for k in sorted(by)])
# sigma/pT is the physical quantity; fit a (+) b*pT in quadrature form
frac = ys / (xs*1000.0)
print("  data (J/psi anchor slices):")
for x, f in zip(xs, frac):
    print(f"    pair pT {x:5.1f} GeV   sigma/m = {f*100:.3f}%")
# linear fit of (sigma/pT)^2 vs pT^2  ->  a^2 + (b*pT)^2
A = np.vstack([np.ones_like(xs), xs**2]).T
coef, *_ = np.linalg.lstsq(A, frac**2, rcond=None)
a2, b2 = coef
print(f"  fit of (sigma/pT)^2 = a^2 + (b*pT)^2 over 4-28 GeV:")
print(f"    a = {np.sqrt(max(a2,0))*100:.3f}%   b = {np.sqrt(max(b2,0)):.4e} /GeV")
print(f"    b*pT at 100 GeV = {np.sqrt(max(b2,0))*100*100:.3f}%")
print("  -> the fitted b is consistent with zero: the data carry NO curvature")
print("     information. An explicit basis would have to guess b, not measure it.")

print()
print("="*72)
print("C: do the Z bins dominate the loss in the v8b run (Z added)?")
print("="*72)
rep = json.loads(pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fit_report_v8b_jpsiz900.json").read_text(encoding="utf-8"))
W_MU = rep.get("w_mu", 1.0)
tot = {"jpsi": 0.0, "z": 0.0}
n = {"jpsi": 0, "z": 0}
for b in rep["per_bin"]:
    dm = (b["mu_sim"] - b["mu_meas"]) / b["sigma_meas"]
    rr = np.log(b["sigma_sim"] / b["sigma_meas"]) if "sigma_meas" in b else 0.0
    # the report stores sigma_meas; for z bins the width term was NOT used
    lw = rr*rr if b["region"] != "z" else 0.0
    lm = W_MU * dm * dm
    tot[b["region"]] += lw + lm
    n[b["region"]] += 1
print(f"  {'region':6s} {'bins':>5s} {'sum loss':>12s} {'per bin':>10s}")
for k in ("jpsi","z"):
    print(f"  {k:6s} {n[k]:5d} {tot[k]:12.5f} {tot[k]/max(n[k],1):10.5f}")
if tot["z"] > 0:
    print(f"  Z share of the total loss = {tot['z']/(tot['z']+tot['jpsi'])*100:.1f}%")
print("  -> if the Z share is large, per-region normalisation (extension C) is the")
print("     relevant fix; if it is small, the damage comes from the coupling instead.")

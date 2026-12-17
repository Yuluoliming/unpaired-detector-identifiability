import json, pathlib
import numpy as np
hv = json.loads(pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/hist_validation.json").read_text(encoding="utf-8"))
print("Data-side mass resolution vs pair pT, from the J/psi anchor slices")
print(f"{'pair pT [GeV]':>16} {'n slices':>9} {'median sigma_data [MeV]':>24}")
rows = hv["regions"]["jpsi"]["rows"]
by = {}
for r in rows:
    lo, hi = r["apt"]
    by.setdefault((round(lo,1), round(hi,1)), []).append(r["sigma_data_MeV"])
xs, ys = [], []
for k in sorted(by):
    v = np.array(by[k])
    print(f"{k[0]:7.1f}-{k[1]:<7.1f} {v.size:9d} {np.median(v):24.1f}")
    xs.append(0.5*(k[0]+k[1])); ys.append(np.median(v))
xs = np.array(xs); ys = np.array(ys)
if xs.size >= 2:
    # relative change of the resolution over the anchored pT span
    print(f"\n  resolution goes {ys.min():.1f} -> {ys.max():.1f} MeV "
          f"({ys.max()/ys.min():.2f}x) across pair pT {xs.min():.0f}-{xs.max():.0f} GeV")
    print(f"  i.e. a LOGARITHMIC slope of {np.polyfit(np.log(xs), np.log(ys), 1)[0]:.2f} "
          f"in sigma vs pT")
print("\nModel prediction across 3.5-100 GeV (single muon):")
scan = json.loads(pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/response_vs_pt.json").read_text(encoding="utf-8"))["scan"]
v = np.array([r["sd_a_pct"] for r in scan])
print(f"  sd(a)/a goes {v.min():.3f}% -> {v.max():.3f}%  ({v.max()/v.min():.2f}x) "
      f"across pT 3.5-100 GeV")

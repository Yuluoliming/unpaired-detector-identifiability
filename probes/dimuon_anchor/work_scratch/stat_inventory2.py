import json, pathlib
import numpy as np

summ = json.loads(pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/anchoring/summary.json").read_text(encoding="utf-8"))
print("=== A. CMS data volumes by region (anchor windows) ===")
print(f"{'region':7s} {'pairs in window':>16s} {'slices':>7s} {'usable':>7s} "
      f"{'min n_win':>10s} {'median n_win':>13s} {'median peak N':>14s}")
tot = 0
for reg, d in summ["regions"].items():
    sl = d["slices"]; tot += sum(s["n_window"] for s in sl)
    ns = [s["n_window"] for s in sl]
    ys = [s["fit"]["yield_events"] for s in sl if "fit" in s]
    print(f"{reg:7s} {sum(ns):16,.0f} {len(sl):7d} {d['n_usable_slices']:7d} "
          f"{min(ns):10,.0f} {np.median(ns):13,.0f} {np.median(ys) if ys else float('nan'):14,.0f}")
print(f"  total across the five disjoint windows: {tot:,.0f}")
print(f"  full dataset: 74,624,201 OS pairs")

print("\n=== B. statistical error on sigma, from the fit itself ===")
print(f"{'region':7s} {'fair slices':>11s} {'median rel err':>15s} {'worst rel err':>14s} {'worst where':>22s}")
stats = {}
for reg, d in summ["regions"].items():
    rows=[]
    for s in d["slices"]:
        f = s.get("fit")
        if not s.get("usable") or not f: continue
        if not f.get("sigma") or not f.get("sigma_err"): continue
        rows.append((f["sigma_err"]/f["sigma"], tuple(s["abseta"]), tuple(s["apt"]), s["n_window"]))
    if rows:
        rel = np.array([r[0] for r in rows])
        w = rows[int(np.argmax(rel))]
        stats[reg] = {"n_slices": len(rows), "median_rel_sigma_err": float(np.median(rel)),
                      "worst_rel_sigma_err": float(rel.max()),
                      "worst_slice": {"abseta": list(w[1]), "apt": list(w[2]), "n_window": w[3]}}
        print(f"{reg:7s} {len(rows):11d} {np.median(rel)*100:14.3f}% {rel.max()*100:13.3f}% "
              f"  eta {w[1]} pT {w[2]}")

print("\n=== C. generated-prior volumes ===")
z = np.load("D:/otus_program_data/dimuon_anchor/zpriors/dimuon_zprior.npz")
srcs = sorted({k.split("__")[0] for k in z.files})
for s in srcs:
    m = z[f"{s}__m"]
    print(f"  {s:7s} {m.size:>9,d} pairs   median m = {np.median(m):8.3f} GeV")
try:
    c = np.loadtxt("D:/otus_program_data/dimuon_anchor/zpriors/continuum_z.csv", delimiter=",", skiprows=1, usecols=1)
    print(f"  {'cont':7s} {c.size:>9,d} pairs   median m = {np.median(c):8.3f} GeV  (separate labelled component)")
except Exception as e:
    print("  continuum:", e)

print("\n=== D. the comparison that matters ===")
cl = json.loads(pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/closure_in_out_of_sample.json").read_text(encoding="utf-8"))
print(f"  closure: {cl.get('n_pass_out_of_sample')}/{cl.get('n_out_of_sample')} out-of-sample")
print(f"  the closure spread (rms of the ratios) is the MODEL error")
med = {r: stats[r]["median_rel_sigma_err"] for r in stats}
print("\n  region   anchor stat err   closure ratio   stat/shift")
for reg in ("jpsi","psi2s","ups1s"):
    if reg in med:
        print(f"  {reg:7s}  {med[reg]*100:6.3f}%          ~2.3% rms       "
              f"{med[reg]/0.023*100:5.1f}%")
json.dump({"data_volume_total_pairs": 74624201,
           "anchor_windows_total": float(tot),
           "per_region_statistics": stats,
           "prior_volumes": {s: int(z[f'{s}__m'].size) for s in srcs}},
          open("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/anchor_statistics.json","w"), indent=1)
print("\nwrote results/ml/anchor_statistics.json")

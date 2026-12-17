import json, pathlib
import numpy as np
summ = json.loads(pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/anchoring/summary.json").read_text(encoding="utf-8"))
print("=== CMS data: events per region and per anchor slice ===")
print(f"{'region':7s} {'pairs in window':>16s} {'slices':>7s} {'usable':>7s} "
      f"{'min n/slice':>12s} {'median n':>10s} {'median yield':>13s}")
tot_all = 0
for reg, d in summ["regions"].items():
    sl = d["slices"]
    n_win = sum(s.get("n", 0) for s in sl)
    tot_all += n_win
    ns = [s.get("n", 0) for s in sl]
    ys = [s.get("fit", {}).get("yield", np.nan) for s in sl if s.get("usable")]
    print(f"{reg:7s} {n_win:16,d} {len(sl):7d} "
          f"{sum(1 for s in sl if s.get('usable')):7d} "
          f"{int(np.min(ns)):12,d} {int(np.median(ns)):10,d} {np.nanmedian(ys):13,.0f}")
print(f"\n  sum over regions (windows overlap is impossible, they are disjoint): {tot_all:,}")
print("  full dataset: 74,624,201 OS pairs (20 shards, 3.5 GB)")

print("\n=== statistical error on sigma from the peak yield:  dsigma/sigma ~ 1/sqrt(2*N_peak) ===")
print(f"{'region':7s} {'slice':>18s} {'N_peak':>10s} {'sigma_meas [MeV]':>16s} {'dsigma/sigma':>13s}")
worst = {}
for reg, d in summ["regions"].items():
    vals=[]
    for s in d["slices"]:
        f = s.get("fit")
        if not s.get("usable") or not f: continue
        N = f.get("yield", 0)
        if N <= 0: continue
        rel = 1.0/np.sqrt(2*N)
        vals.append(rel)
    if vals:
        worst[reg] = {"median_rel_err": float(np.median(vals)), "max_rel_err": float(np.max(vals)),
                      "n_slices": len(vals)}
for reg, v in worst.items():
    print(f"  {reg:7s} median dsigma/sigma = {v['median_rel_err']*100:.3f}%   "
          f"worst = {v['max_rel_err']*100:.3f}%   ({v['n_slices']} slices)")
json.dump(worst, open("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/anchor_statistics.json","w"), indent=1)
print("\nwrote results/ml/anchor_statistics.json")

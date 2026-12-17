"""Step 6: assemble answers.npz (the fifteen arrays of section 8) and collect the report numbers."""
import sys, time, json
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
import impl as I

OUT = r"C:\Users\AhrixMarin\Desktop\otus_program\studies\REV21"
t0 = time.time()
fit = np.load(OUT + r"\fit.npz")
nodes = np.load(OUT + r"\nodes.npz")
tab = np.load(OUT + r"\tables.npz")
ds = np.load(OUT + r"\data_side.npz")
cnt = dict(line.split() for line in open(OUT + r"\step2_counts.txt"))
cnt = {k: int(v) for k, v in cnt.items()}

par = fit["par"].astype(np.float64)
e1 = fit["e1"].astype(np.float64)
e2 = fit["e2"].astype(np.float64)
fit_passes = np.array(float(fit["fit_passes"].item()))
yc = nodes["yc"].astype(np.float64)
T1 = tab["T1"].astype(np.float64)
T2 = tab["T2"].astype(np.float64)
rake_rounds = np.array(float(tab["rake_rounds"].item()))
w0_sum = np.array(float(nodes["w0_sum"].item()))
w_first = tab["w_first"].astype(np.float64)
w_sum = np.array(float(tab["w_sum"].item()))
a_low = ds["a_low"].astype(np.float64)
a_high = ds["a_high"].astype(np.float64)
dphi_s_first = ds["dphi_s"][:200000].astype(np.float64)
above = ds["above"]
v = ds["v"]
data_sum = np.array(float(v[above].sum()))

np.savez(OUT + r"\answers.npz",
         par=par, e1=e1, e2=e2, fit_passes=fit_passes, yc=yc, T1=T1, T2=T2,
         rake_rounds=rake_rounds, w0_sum=w0_sum, w_first=w_first, w_sum=w_sum,
         a_low=a_low, a_high=a_high, dphi_s_first=dphi_s_first, data_sum=data_sum)
print("answers.npz written")

chk = np.load(OUT + r"\answers.npz")
print("keys", sorted(chk.files), " count", len(chk.files))
for k in sorted(chk.files):
    a = chk[k]
    print("  %-12s shape %-12s dtype %-8s finite %s  first %.10g"
          % (k, str(a.shape), a.dtype, bool(np.all(np.isfinite(a))),
             float(a.ravel()[0]) if a.size else float("nan")))

free1 = fit["free1"]; free2 = fit["free2"]
d_pt = ds["d_pt"]
valid = d_pt > 300
sub = {
    "rows": cnt["rows"], "inwin": cnt["inwin"], "above": cnt["above"],
    "inwin_above": cnt["inwin_above"], "kept_rows": cnt["kept_rows"],
    "groups_all": cnt["groups_all"], "groups_kept": cnt["groups_kept"],
    "data_pairs": int(v.size),
    "data_win": int(np.sum(ds["region"] == 0)),
    "data_low": int(np.sum(ds["region"] == -1)),
    "data_high": int(np.sum(ds["region"] == 1)),
    "data_above": int(above.sum()),
    "data_sum": float(data_sum),
    "data_var": float(np.sum(v[above] ** 2)),
    "a_low": a_low.tolist(), "a_high": a_high.tolist(),
    "cells": [int(c) for c in ds["cells"]],
    "B": ds["B"].tolist(), "n_low": ds["n_low"].tolist(), "n_high": ds["n_high"].tolist(),
    "free_e1": int(free1.sum()), "free_e2": int(free2.sum()),
    "n_valid": int(valid.sum()),
    "valid_per_y": [int(np.sum(valid[j])) for j in range(I.N_Y)],
    "fit_passes": float(fit_passes), "fit_change": float(fit["change"].item()),
    "par": par.tolist(), "e1": e1.tolist(), "e2": e2.tolist(),
    "yc": yc.tolist(), "rake_rounds": float(rake_rounds),
    "rake_move": float(tab["move"].item()),
    "T1_zero": int(np.sum(T1 == 0)), "T2_zero": int(np.sum(T2 == 0)),
    "T1_size": int(T1.size), "T2_size": int(T2.size),
    "w0_sum": float(w0_sum), "w_sum": float(w_sum),
    "w_first_len": int(w_first.size), "w_first_sum": float(w_first.sum()),
}
reg = ds["region"]
sb = (reg == -1) | (reg == 1)
dphi_raw = np.load(r"D:\otus_program_data\weights_background_review_kit\j5\data_rows.npz")["dphi"]
sub["sideband_mean_dphi"] = float(np.mean(dphi_raw[sb]))
sub["sideband_mean_dphi_s"] = float(np.mean(ds["dphi_s"][sb]))
sub["sideband_mean_dphi_above"] = float(np.mean(dphi_raw[sb & above]))
sub["sideband_mean_dphi_s_above"] = float(np.mean(ds["dphi_s"][sb & above]))
sub["dphi_s_first_sum"] = float(dphi_s_first.sum())
with open(OUT + r"\report_numbers.json", "w", encoding="utf-8") as f:
    json.dump(sub, f, indent=1)
print("elapsed %.1f s" % (time.time() - t0))

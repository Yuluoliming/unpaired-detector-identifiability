import json, os
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); P = os.path.join(H, "..")
cells = ["2", "3", "7", "8", "12", "13", "17", "18"]
st = json.load(open(os.path.join(P, "2026-11-29_fit_library/kstage.json")))["J"]["cells"]
newJ = json.load(open(os.path.join(H, "jtc_table.json"))); oldJ = json.load(open(os.path.join(P, "2026-12-03_jpsi_table_cut_after_kernel/jtc_table.json")))
jmh = json.load(open(os.path.join(P, "2026-12-03_jpsi_model_histograms/jmh_hist.json")))
tref = np.array(newJ["theta_ref"])
out = {}
# T1
w = 0; wq = 0
for c in cells:
    s = jmh["out"]["theta_A"][c]["std"]; n = s["n_win"]; m = s["sum_m"] / n
    ex = {"fw": n / s["n_tot"], "n": n, "mean": m, "var": s["sum_m2"] / n - m * m}
    for k, v in ex.items():
        w = max(w, abs(newJ["theta0"][c][k] / v - 1))
    wq = max(wq, abs(newJ["theta0"][c]["charge"] - s["sum_q"] / n))
out["T1"] = {"max_rel": w, "charge_abs": wq, "passed": bool(w <= 1e-9 and wq <= 1e-9)}
print("T1 max relative %.2e charge abs %.2e -> %s" % (w, wq, out["T1"]["passed"]))
# T2 against H2
h2 = json.load(open(os.path.join(P, "2026-12-03_jpsi_model_histograms/jmh_analysis.json")))["H2"]["theta_A"]
t2 = {}; worst = 0
print("T2 cell | old base - new linear(0) in data errors (mean, var) | -H2 (mean, var) | difference")
for c in cells:
    r = {}
    for key, err in (("mean", st[c]["sd_mean"]), ("var", st[c]["sd_var"])):
        lin0 = newJ["theta0"][c][key] + sum(newJ["d"][str(k)][c][key] * (0 - tref[k]) for k in range(12))
        x = (oldJ["theta0"][c][key] - lin0) / err
        y = -h2[c][key]["in_data_errors"]
        r[key] = {"old_minus_newlinear": x, "minus_H2": y, "diff": x - y}
        worst = max(worst, abs(x - y))
    t2[c] = r
    print("%3s | %+.2f %+.2f | %+.2f %+.2f | %+.2f %+.2f" % (c, r["mean"]["old_minus_newlinear"], r["var"]["old_minus_newlinear"], r["mean"]["minus_H2"], r["var"]["minus_H2"], r["mean"]["diff"], r["var"]["diff"]))
out["T2"] = {"cells": t2, "worst": worst, "passed": bool(worst <= 0.3)}
print("T2 worst %.2f -> %s" % (worst, out["T2"]["passed"]))
# T3
lin = {"J": json.load(open(os.path.join(H, "linearity_J.json"))), "Z": json.load(open(os.path.join(H, "linearity_Z.json")))}
json.dump(lin, open(os.path.join(H, "linearity.json"), "w"), indent=1)
for res in ("J", "Z"):
    mx = (0, None)
    per = {}
    for dname, rows in lin[res]["cells"].items():
        best = (0, None)
        for c, r in rows.items():
            for key, v in r.items():
                if abs(v["in_data_errors"]) > abs(best[0]):
                    best = (v["in_data_errors"], "cell %s %s" % (c, key))
        per[dname] = best
        if abs(best[0]) > abs(mx[0]): mx = (best[0], dname + " " + best[1])
    out["T3_" + res] = {"per_delta": per, "largest": mx}
    print("T3 %s largest %.3f (%s); per delta: %s" % (res, mx[0], mx[1], {k: (round(v[0], 3), v[1]) for k, v in per.items()}))
# new base minus old linear prediction at theta_ref
print("\nJ/psi new base - OLD table linear prediction at theta_ref: mean MeV, var %")
for c in cells:
    o = {}
    for key in ("mean", "var"):
        lp = oldJ["theta0"][c][key] + sum(oldJ["d"][str(k)][c][key] * tref[k] for k in range(12))
        o[key] = (newJ["theta0"][c][key] - lp) * (1e3 if key == "mean" else 1) if key == "mean" else 100 * (newJ["theta0"][c][key] / lp - 1)
    print(c, "%+.2f MeV %+.2f %%" % (o["mean"], o["var"]))
oldZ0 = json.load(open(os.path.join(P, "2026-12-03_z_table_weighted/zt_theta0.json")))["cells"]["Z"]["moments"]
oldZd = json.load(open(os.path.join(P, "2026-12-03_z_table_weighted/zt_ktheta.json")))["res"]["Z"]["d"]
newZ0 = json.load(open(os.path.join(H, "zt_theta0.json")))["cells"]["Z"]["moments"]
print("Z new base - OLD linear at theta_ref")
zz = {}
for c in ("4", "8", "9", "13", "14", "19"):
    o = {}
    for key in ("mean", "var"):
        lp = oldZ0[c][key] + sum(oldZd[str(k)][c][key] * tref[k] for k in range(12))
        o[key] = ((newZ0[c][key] - lp) * 1e3) if key == "mean" else 100 * (newZ0[c][key] / lp - 1)
    zz[c] = o
    print(c, "%+.2f MeV %+.2f %%" % (o["mean"], o["var"]))
out["Z_new_minus_oldlinear"] = zz
# derivative changes theta=0 -> theta_ref
names = ["a_g0", "kappa_g0", "c_g0", "s_g0", "d_g0", "eps_g0", "a_g1", "kappa_g1", "c_g1", "s_g1", "d_g1", "eps_g1"]
pri = np.array(newJ["priors"])
newZd = json.load(open(os.path.join(H, "zt_ktheta.json")))["res"]["Z"]["d"]
errZ = {c: json.load(open(os.path.join(P, "2026-11-29_fit_library/kstage.json")))["Z"]["cells"].get(c) for c in ("4", "8", "9", "13", "14", "19")}
for res, old, new, cl, errs in (("J", oldJ["d"], newJ["d"], cells, st), ("Z", oldZd, newZd, ["4", "8", "9", "13", "14"], errZ)):
    L = []
    for k in range(12):
        for c in cl:
            for key, ek in (("mean", "sd_mean"), ("var", "sd_var")):
                a, b = old[str(k)][c][key], new[str(k)][c][key]
                L.append((abs(b - a) * pri[k] / errs[c][ek], names[k], c, key, a, b))
    L.sort(reverse=True)
    print("\n%s derivative changes theta=0 -> theta_ref, (change x prior)/data error, mean and var rows" % res)
    for x in L[:8]: print("%.2f %s cell %s %s  %.4g -> %.4g (ratio %.2f)" % (x[0], x[1], x[2], x[3], x[4], x[5], x[5] / x[4] if x[4] else float("nan")))
    out["dchg_" + res] = [list(map(str, x)) for x in L[:8]]
json.dump(out, open(os.path.join(H, "ref_analysis.json"), "w"), indent=1, default=str)

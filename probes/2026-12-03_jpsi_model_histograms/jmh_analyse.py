import json, os
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); T = os.path.join(H, "..", "2026-12-03_jpsi_table_cut_after_kernel")
R = json.load(open(os.path.join(H, "jmh_hist.json")))
tab = json.load(open(os.path.join(T, "jtc_table.json")))
ex = json.load(open(os.path.join(T, "jtc_extras.json")))
st = json.load(open(os.path.join(H, "../2026-11-29_fit_library/kstage.json")))["J"]["cells"]
cells = ["2", "3", "7", "8", "12", "13", "17", "18"]
pri = np.array(tab["priors"]); hh = np.array([tab["h"][str(k)] for k in range(12)])
def mom(s):
    n = s["n_win"]; m = s["sum_m"] / n
    return {"fw": n / s["n_tot"], "n": n, "mean": m, "var": s["sum_m2"] / n - m * m, "charge": s["sum_q"] / n}
out = {"H1": {}, "H2": {}}
w1 = 0; 
for c in cells:
    o = R["out"]["theta_0"][c]; m = mom(o["std"]); t0 = tab["theta0"][c]
    e = {k: abs(m[k] / t0[k] - 1) for k in ("n", "fw", "mean", "var")}; e["charge_abs"] = abs(m["charge"] - t0["charge"])
    # binned
    h10 = np.array(o["h10_w"]); h5 = np.array(o["h5_w"])
    c10 = 2.60 + 0.01 * (np.arange(95) + 0.5); c5 = 2.60 + 0.005 * (np.arange(190) + 0.5)
    wm10 = (c10 > 2.95) & (c10 < 3.25); wm5 = (c5 > 2.95) & (c5 < 3.25)
    b = {}
    for tag, hw, cc, wm, hb in (("10", h10, c10, wm10, 0.01), ("5", h5, c5, wm5, 0.005)):
        n = hw[wm].sum(); mean = (hw[wm] * cc[wm]).sum() / n; var = (hw[wm] * cc[wm] ** 2).sum() / n - mean ** 2
        b[tag] = {"sum_w_rel": n / m["n"] - 1, "dmean_MeV": 1e3 * (mean - m["mean"]), "dvar_rel": var / m["var"] - 1, "dvar_sheppard_rel": (var - hb * hb / 12) / m["var"] - 1}
    out["H1"][c] = {"exact": e, "binned": b}
H1 = out["H1"]
print("H1 exact: max rel n %.2e fw %.2e mean %.2e var %.2e charge abs %.2e" % tuple(max(H1[c]["exact"][k] for c in cells) for k in ("n", "fw", "mean", "var", "charge_abs")))
for tag in ("10", "5"):
    print("H1 binned %s MeV: max |sum w rel| %.2e, max |dmean| %.3f MeV, dvar rel range %.4f..%.4f, after Sheppard max |%.4f|" % (tag, max(abs(H1[c]["binned"][tag]["sum_w_rel"]) for c in cells), max(abs(H1[c]["binned"][tag]["dmean_MeV"]) for c in cells),
          min(H1[c]["binned"][tag]["dvar_rel"] for c in cells), max(H1[c]["binned"][tag]["dvar_rel"] for c in cells), max(abs(H1[c]["binned"][tag]["dvar_sheppard_rel"]) for c in cells)))
out["H1_passed"] = bool(all(H1[c]["exact"]["n"] <= 1e-9 and H1[c]["exact"]["fw"] <= 1e-9 and H1[c]["exact"]["mean"] <= 1e-9 and H1[c]["exact"]["var"] <= 1e-8 and H1[c]["exact"]["charge_abs"] <= 1e-9 for c in cells))
print("H1 exact passed:", out["H1_passed"])
# H2
sc = ex["step_check"]; names = ["a_g0", "kappa_g0", "c_g0", "s_g0", "d_g0", "eps_g0", "a_g1", "kappa_g1", "c_g1", "s_g1", "d_g1", "eps_g1"]
allpass = True
print("H2: cell | theta_A: dmean err units, line | dvar | theta_B: dmean | dvar")
for th in ("theta_A", "theta_B"):
    out["H2"][th] = {}
    tv = np.array(R["thetas"][th])
    for c in cells:
        mo = mom(R["out"][th][c]["std"]); t0 = tab["theta0"][c]; row = {}
        for key, err in (("mean", st[c]["sd_mean"]), ("var", st[c]["sd_var"])):
            lin = t0[key] + sum(tab["d"][str(k)][c][key] * tv[k] for k in range(12))
            diff = mo[key] - lin
            # line: 3 x model sampling error, and odd (cubic) term from the 2%/1% step check
            samp = ex["cells"][c]["err_mean_MeV"] * 1e-3 if key == "mean" else ex["cells"][c]["err_var_pct"] / 100 * t0["var"]
            cub = 0.0
            for k in range(12):
                d1, d2 = sc[names[k]][key][c]["d1pct"], sc[names[k]][key][c]["d2pct"]
                if d1 != 0 and abs(d1) * pri[k] > 1e-3 * err:
                    cc_ = (d2 / d1 - 1) / (3 * hh[k] ** 2)
                    cub += abs(cc_ * d1 * tv[k] ** 3)
            line = max(3 * samp, cub)
            row[key] = {"diff": diff, "in_data_errors": diff / err, "line": line, "cubic_term": cub, "sampling_3": 3 * samp, "passed": bool(abs(diff) <= line)}
            allpass &= row[key]["passed"]
        out["H2"][th][c] = row
        print("%-7s %3s | mean %+7.2f (line %.2f) | var %+7.2f (line %.2f)" % (th, c, row["mean"]["in_data_errors"], row["mean"]["line"] / st[c]["sd_mean"], row["var"]["in_data_errors"], row["var"]["line"] / st[c]["sd_var"]))
out["H2_all_passed"] = bool(allpass)
print("H2 all passed:", allpass)
json.dump(out, open(os.path.join(H, "jmh_analysis.json"), "w"), indent=1)

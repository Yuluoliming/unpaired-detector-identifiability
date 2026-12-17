# -*- coding: utf-8 -*-
"""Reads jsa_real.json: K1, per-cell differences, comparison with the data's errors, the floor, the systematic rows.
Probe level numbers."""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
FIT = os.path.join(os.path.dirname(os.path.dirname(HERE)), "probes", "2026-11-29_fit_library")
R = json.load(open(os.path.join(HERE, "jsa_real.json"), encoding="utf-8"))
M = R["moments"]
ref = json.load(open(os.path.join(FIT, "kpool_v5.json"), encoding="utf-8"))["cells"]
st = json.load(open(os.path.join(FIT, "kstage.json"), encoding="utf-8"))["J"]["cells"]
FLOOR = 2.67
cells = [str(c) for c in (2, 3, 7, 8, 12, 13, 17, 18)]
out = {"cells": {}, "K1": {}}
k1m = k1v = k1f = 0.0
for c in cells:
    r = ref[c]["jpg2_all"]; a = M["a"][c]
    d = {"dmean_MeV": 1e3 * (a["mean"] - r["mean"]), "dvar_pct": 100 * (a["var"] / r["var"] - 1),
         "dfw_rel_pct": 100 * (a["fw"] / r["fw"] - 1)}
    out["K1"][c] = d
    k1m = max(k1m, abs(d["dmean_MeV"])); k1v = max(k1v, abs(d["dvar_pct"])); k1f = max(k1f, abs(d["dfw_rel_pct"]))
out["K1_max"] = {"dmean_MeV": k1m, "dvar_pct": k1v, "dfw_rel_pct": k1f,
                 "passed": bool(k1m <= 0.05 and k1v <= 0.6 and k1f <= 0.3)}
print("K1 max |dmean| %.3f MeV  |dvar| %.3f %%  |dfw/fw| %.3f %%  -> %s" % (k1m, k1v, k1f, out["K1_max"]["passed"]))
for c in cells:
    print("  K1 cell %2s: %+.3f MeV %+.3f %% %+.3f %%" % (c, out["K1"][c]["dmean_MeV"], out["K1"][c]["dvar_pct"], out["K1"][c]["dfw_rel_pct"]))
print("\ncell | stat err: mean MeV, var %%, count %%, charge |  W1: dfw%% dmean dvar%% dq | W2: dfw%% dmean dvar%% dq | dmean/err W1 W2 | trim dmean W1 | in/out share")
for c in cells:
    s = st[c]; a = M["a"][c]
    e_mean = 1e3 * s["sd_mean"]; e_var = 100 * s["sd_var"] / s["var"]; e_cnt = 100 / np.sqrt(s["data_window"])
    e_q = np.sqrt(s["sd_charge"])        # kstage's sd_charge is a variance (1.48e-9 -> 3.85e-5)
    e_q_check = np.sqrt(R["sums"]["a"][c]["sum_q2"] / R["sums"]["a"][c]["n_win"] / s["data_window"])
    row = {"stat_mean_MeV": e_mean, "stat_var_pct": e_var, "stat_count_pct": e_cnt, "stat_q": e_q, "stat_q_check_from_model_q2": e_q_check}
    for w in ("W1", "W2"):
        b = M["b_" + w][c]
        row[w] = {"dfw_pct": 100 * (b["fw"] / a["fw"] - 1), "dmean_MeV": 1e3 * (b["mean"] - a["mean"]),
                  "dvar_pct": 100 * (b["var"] / a["var"] - 1), "dq": b["q"] - a["q"]}
        row[w]["dmean_over_stat"] = row[w]["dmean_MeV"] / e_mean
        row[w]["dmean_over_floor"] = row[w]["dmean_MeV"] / FLOOR
        row[w]["dvar_over_stat"] = row[w]["dvar_pct"] / e_var
        row[w]["dfw_over_stat"] = row[w]["dfw_pct"] / e_cnt
        row[w]["dq_over_stat"] = row[w]["dq"] / e_q
    t = M["b_W1_trim"][c]; at = M["a_trim"][c]
    row["trim_W1_dmean_MeV"] = 1e3 * (t["mean"] - at["mean"])
    row["trim_W2_dmean_MeV"] = 1e3 * (M["b_W2_trim"][c]["mean"] - at["mean"])
    row["trim_W1_dvar_pct"] = 100 * (t["var"] / at["var"] - 1)
    sa = R["sums"]["a"][c]["n_win"]
    row["in_share_W1"] = R["sums"]["in_W1"][c]["n_win"] / sa
    row["out_share"] = R["sums"]["out"][c]["n_win"] / sa
    row["spread_mean_MeV"] = row["W2"]["dmean_MeV"] - row["W1"]["dmean_MeV"]
    row["spread_var_pct"] = row["W2"]["dvar_pct"] - row["W1"]["dvar_pct"]
    out["cells"][c] = row
    print("%3s | %.3f %.3f %.3f %.1e | %+.3f %+.3f %+.3f %+.1e | %+.3f %+.3f %+.3f %+.1e | %+.2f %+.2f | %+.3f | %.4f %.4f" % (
        c, e_mean, e_var, e_cnt, e_q, row["W1"]["dfw_pct"], row["W1"]["dmean_MeV"], row["W1"]["dvar_pct"], row["W1"]["dq"],
        row["W2"]["dfw_pct"], row["W2"]["dmean_MeV"], row["W2"]["dvar_pct"], row["W2"]["dq"],
        row["W1"]["dmean_over_stat"], row["W2"]["dmean_over_stat"], row["trim_W1_dmean_MeV"], row["in_share_W1"], row["out_share"]))
print("q error check (kstage sqrt(sd_charge) vs model q2): ", [(round(out['cells'][c]['stat_q'], 7), round(out['cells'][c]['stat_q_check_from_model_q2'], 7)) for c in cells[:3]])
# predictions
cl = out["cells"]
ipt2 = ["2", "7", "12", "17"]; ipt3 = ["3", "8", "13", "18"]
P = {}
P["P1_positive_mean_all"] = all(cl[c][w]["dmean_MeV"] > 0 for c in cells for w in ("W1", "W2"))
P["P2"] = bool(all(0.1 <= cl[c]["W1"]["dmean_MeV"] <= 1.5 for c in ipt2) and all(abs(cl[c]["W1"]["dmean_MeV"]) < 0.3 for c in ipt3))
P["P3_below_floor"] = bool(all(abs(cl[c][w]["dmean_MeV"]) < FLOOR for c in cells for w in ("W1", "W2")))
P["P3_exceeds_stat_in_ge2"] = bool(sum(abs(cl[c]["W1"]["dmean_over_stat"]) > 1 for c in cells) >= 2)
P["P4"] = bool(all(0.3 <= cl[c]["W1"]["dvar_pct"] <= 5 for c in ipt2) and all(abs(cl[c]["W1"]["dvar_pct"]) < 1 for c in ipt3))
sg = [np.sign(cl[c]["W1"]["dfw_pct"]) for c in cells]
P["P5"] = bool(all(abs(cl[c]["W1"]["dfw_pct"]) <= 3 for c in cells) and len(set(sg)) == 1)
P["P6_spread_lt_35pct"] = bool(all(abs(cl[c]["spread_mean_MeV"]) < 0.35 * abs(cl[c]["W1"]["dmean_MeV"]) and abs(cl[c]["spread_var_pct"]) < 0.35 * abs(cl[c]["W1"]["dvar_pct"]) for c in cells))
P["P7_trim_lt_10pct"] = bool(all(abs(cl[c]["trim_W1_dmean_MeV"] - cl[c]["W1"]["dmean_MeV"]) < 0.1 * abs(cl[c]["W1"]["dmean_MeV"]) for c in cells))
out["predictions"] = {k: bool(v) for k, v in P.items()}
print(json.dumps(out["predictions"]))
# the existing rows, in scale: statistical-unit entries of ksyst_table1.json J
tb = json.load(open(os.path.join(FIT, "ksyst_table1.json"), encoding="utf-8"))["J"]
out["ksyst_table1_J_syst_over_stat"] = {n: float(x) for n, x in zip(tb["names"], tb["syst_over_stat"])} if isinstance(tb["syst_over_stat"], list) else tb["syst_over_stat"]
json.dump(out, open(os.path.join(HERE, "jsa_analysis.json"), "w", encoding="utf-8"), indent=1)

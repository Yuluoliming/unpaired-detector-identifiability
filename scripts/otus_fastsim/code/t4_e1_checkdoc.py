import json, numpy as np
base = r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify\T4"
d = json.load(open(base + r"\E1_charge_phi_eta_structure.json", encoding="utf-8"))
fd = json.load(open(base + r"\E1_fit_data.json", encoding="utf-8"))
z = d["summary"]["z_data_mc"]["max_abs_diff"]
diffs = [b["diff"] for b in d["z_bin_by_bin_data_minus_mc"]]
print("n bins", len(diffs), "|d|>1e-3:", sum(abs(x) > 1e-3 for x in diffs))
print("ups frac multi:", fd["caveats"]["ups1s"]["frac_pairs_in_multi_pair_events"],
      "mean pairs", fd["caveats"]["ups1s"]["pairs_per_event_mean"])
print("ups n_pairs_sel", fd["caveats"]["ups1s"]["n_pairs_sel"])
for role in ("plus", "minus"):
    a = [b["dmm"] for b in fd["bins"]["ups1s"] if b["role"] == role and b["category"] in ("a","b")]
    al = [b["alt"]["dmm"] for b in fd["bins"]["ups1s"] if b["role"] == role and b["category"] in ("a","b")]
    print("ups", role, "anchor std %.3e alt std %.3e" % (np.std(a), np.std(al)))
print("MC phases:")
for role in ("plus", "minus"):
    for e in range(4):
        b = d["shape_a_b"]["z_mc"][role][str(e)]
        print(" ", role, e, "A=%.3e A_err=%.1e phi0=%+.3f +- %.3f chi2/ndf=%.1f" % (
            b["A"], b["A_err"], b["phase"], b["phase_err"], b["chi2_ndf"]))

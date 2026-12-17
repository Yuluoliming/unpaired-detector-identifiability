import json
p = r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify\T4\E1_charge_phi_eta_structure.json"
d = json.load(open(p, encoding="utf-8"))
for res in ("jpsi", "ups1s", "z"):
    for role in ("plus", "minus"):
        print("### %s %s" % (res, role))
        for e in range(4):
            b = d["shape_a_b"][res][role].get(str(e))
            if not b or not b.get("converged"):
                print("| %d | 未收敛 | | | | | |" % e); continue
            al = b.get("alt_model") or {}
            print("| [%+.1f, %+.1f) | %.3e ± %.1e | %+.3f ± %.3f | %.1f/%d | %.1e | %+.2f |" % (
                b["eta_lo"], b["eta_hi"], b["A"], b["A_err"], b["phase"], b["phase_err"],
                b["chi2"], b["ndf"], al.get("A", float("nan")), al.get("phase", float("nan"))))
# Z per-eta mean data-MC
print("\nper_eta_mean_diff:", json.dumps(d["summary"]["z_data_mc"]["per_eta_mean_diff"]))
# Z per-eta amp comparison (data vs mc)
for e in range(4):
    bp = d["shape_a_b"]["z"]["plus"].get(str(e)); bm = d["shape_a_b"]["z"]["minus"].get(str(e))
    mp = d["shape_a_b"]["z_mc"]["plus"].get(str(e)); mm = d["shape_a_b"]["z_mc"]["minus"].get(str(e))
    print("eta%d plus A_data=%.3e A_mc=%.3e d=%+.2e | minus A_data=%.3e A_mc=%.3e d=%+.2e" % (
        e, bp["A"], mp["A"], bp["A"]-mp["A"], bm["A"], mm["A"], bm["A"]-mm["A"]))
print("chi2_ndf mc plus:", [round(d["shape_a_b"]["z_mc"]["plus"][str(e)]["chi2_ndf"],1) for e in range(4)])
print("bin counts data:", {k: len(v) for k,v in d["bins"].items()})

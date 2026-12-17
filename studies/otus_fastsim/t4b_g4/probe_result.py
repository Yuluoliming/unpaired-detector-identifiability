import json, os
W = os.path.dirname(os.path.abspath(__file__))
for st in ("jpsi", "psi2s"):
    r = json.load(open(os.path.join(W, "result_%s.json" % st), encoding="utf-8"))
    print("=" * 20, st, r["generated_at_utc"])
    print("acc pairs no/fsr:", r["acceptance"]["n_acc_noFSR"], r["acceptance"]["n_acc_FSR"])
    print("flags no:", r["flags"]["noFSR"])
    print("flags fs:", r["flags"]["FSR"])
    for tier, rec in r["pooled"].items():
        print("- tier", tier, "n", rec["n_pairs_noFSR"], rec["n_pairs_FSR"], "bin", rec["bin_width_MeV"], "status", rec["status"])
        for m in ("modelA", "modelB"):
            d = rec["dmu_over_mu"][m]
            s = rec["dsigma_over_sigma"][m]
            f0 = rec["fits"][m]["noFSR"]
            f1 = rec["fits"][m]["FSR"]
            print("   ", m, "conv", f0.get("converged"), f1.get("converged"), "nwin", f0.get("n_window"), f1.get("n_window"),
                  "mu", f0.get("mu"), f1.get("mu"), "sig", f0.get("sigma"), f1.get("sigma"))
            print("      dmu", d)
            print("      dsig", s)
    print("per-cell literal:")
    for c in r["per_cell_literal"]:
        print("   ", c["label"], c["status"], "ngen", c["n_gen_noFSR"], c["n_gen_FSR"], "nacc", c["n_acc_noFSR"], c["n_acc_FSR"],
              "nwin", c["fits"]["modelA"]["noFSR"].get("n_window"), "mref", c["m_ref_noFSR"])
    if st == "jpsi":
        anchor = r["anchor"]
        print("anchor inclusive:", anchor["inclusive"])
        print("anchor rows:", len(anchor["cells"]), "csv header:", anchor["csv_header"])
        mx_mu = None; mx_sig = None
        for e in anchor["mixed_scope_reference"]["by_cell"]:
            for m in ("modelA", "modelB"):
                if e["ratio_mu"][m] is not None:
                    if mx_mu is None or e["ratio_mu"][m] > mx_mu[0]:
                        mx_mu = (e["ratio_mu"][m], e["ieta"], e["ipt"], m)
                if e["ratio_sigma"][m] is not None:
                    if mx_sig is None or e["ratio_sigma"][m] > mx_sig[0]:
                        mx_sig = (e["ratio_sigma"][m], e["ieta"], e["ipt"], m)
        print("max ratio_mu:", mx_mu, "max ratio_sigma:", mx_sig)
        print("mixed inclusive:", anchor["mixed_scope_reference"]["inclusive"])
    print("repro:", r["reproducibility_check"]["noFSR"].get("pt_reco"), r["reproducibility_check"]["FSR"].get("pt_reco"))

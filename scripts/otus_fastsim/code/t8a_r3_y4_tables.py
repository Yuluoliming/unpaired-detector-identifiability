# -*- coding: utf-8 -*-
"""Emit markdown tables for report sections 4.6/4.7 from verify/T8a-r3/Y4_ladder.json."""
import json, os, sys

P = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify", "T8a-r3", "Y4_ladder.json")


def f(v, nd=4, signed=True):
    if v is None:
        return "—"
    if isinstance(v, float) and v != v:
        return "NaN"
    fmt = "%+.*f" if signed else "%.*f"
    return fmt % (nd, v)


def main():
    d = json.load(open(SRC, encoding="utf-8"))
    print("status:", json.dumps(d.get("status"), ensure_ascii=False))
    for region, blk in d.get("onia", {}).items():
        t = blk["table"]
        print()
        print("### onia %s  (identity_pass=%s, n_pairs=%s, wall=%s s)"
              % (region, blk["identity_pass"], blk.get("truth_n_pairs"), blk.get("wall_s")))
        print("| 步 | n_entries | μ (MeV) | σ (MeV) | 累计 Δμ/μ (%) | 累计 Δσ/σ (%) | 增量 Δσ (%) | 3×误差 (%) | 显著(σ) | χ²/ndf |")
        print("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        for r in t["rows"]:
            sig = "是" if r["significant_sigma"] else "否"
            if r["step"] == "O":
                print("| O | %d | %.2f | %.2f | — | — | — | — | — | %.2f |"
                      % (r["n_entries"], r["mu_MeV"], r["sigma_MeV"], r["chi2_ndf"]))
            else:
                err = r["err_sigma_pct"]
                print("| %s | %d | %.2f | %.2f | %s | %s | %s | %s | %s | %.2f |"
                      % (r["step"], r["n_entries"], r["mu_MeV"], r["sigma_MeV"],
                         f(r["rel_mu_pct"]), f(r["rel_sigma_pct"]),
                         f(r["delta_sigma_pct"]), f(err), sig, r["chi2_ndf"]))
        # bootstrap summary of S5 / S6
        b = blk.get("bootstrap") or {}
        for k in ("S5", "S6"):
            if k in b:
                bb = b[k]
                print("\nbootstrap %s: n_ok=%s  relσ mean %s sd %s  q16 %s q84 %s; deltaσ mean %s sd %s"
                      % (k, bb.get("n_ok"), f(bb.get("rel_sigma_mean_pct")),
                         f(bb.get("rel_sigma_sd_pct")), f(bb.get("rel_sigma_q16")),
                         f(bb.get("rel_sigma_q84")), f(bb.get("delta_sigma_pct")),
                         f(bb.get("delta_sigma_sd_pct"))))
        # pt dependence
        pd = (d.get("pt_dependence") or {}).get(region) or {}
        st = (pd.get("steps") or {}).get("S5")
        if st:
            for lab in ("mu", "sigma"):
                x = st.get(lab)
                if x:
                    print("pt slope S5 %s: b=%s %%/GeV^-1  se=%s  t=%s  dof=%d  p=%s"
                          % (lab, f(x["slope_pct_per_inv_gev"], 4), f(x["se"], 4),
                             f(x["t"], 3), x["dof"], f(x["p"], 4)))
    z = d.get("z")
    if z:
        print()
        print("### z (identity_pass=%s, status=%s, wall=%s s)"
              % (z["identity_pass"], z["status"], z.get("wall_s")))
        print("| 步 | n_entries | μ (GeV) | σ (GeV) | 累计 Δμ/μ (%) | 累计 Δσ/σ (%) | 增量 Δσ (%) | 3×误差 (%) | 显著(σ) | χ²/ndf |")
        print("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        for r in z["table"]["rows"]:
            if r.get("failed"):
                print("| %s | FAILED | — | — | — | — | — | — | — | — |" % r["step"])
                continue
            if r["step"] == "O":
                print("| O | %d | %.6f | %.6f | — | — | — | — | — | %.2f |"
                      % (r["n_entries"], r["mu_MeV"] / 1e3, r["sigma_MeV"] / 1e3, r["chi2_ndf"]))
            else:
                print("| %s | %d | %.6f | %.6f | %s | %s | %s | %s | %s | %.2f |"
                      % (r["step"], r["n_entries"], r["mu_MeV"] / 1e3, r["sigma_MeV"] / 1e3,
                         f(r["rel_mu_pct"]), f(r["rel_sigma_pct"]), f(r["delta_sigma_pct"]),
                         f(r["err_sigma_pct"]),
                         "是" if r["significant_sigma"] else "否", r["chi2_ndf"]))
        print("\ns_scan:", json.dumps(z.get("s_scan"), ensure_ascii=False)[:600])
        print("old_kernel_variant:", json.dumps(z.get("old_kernel_variant"), ensure_ascii=False)[:400])
    for k in ("L7", "L8"):
        v = d.get(k)
        print()
        print(k, ":", "missing" if v is None else json.dumps(
            {kk: v[kk] for kk in list(v)[:12]}, ensure_ascii=False)[:600])


if __name__ == "__main__":
    main()

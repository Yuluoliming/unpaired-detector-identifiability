
import json, numpy as np
d = json.load(open(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify\T8a\U3_kernel.json", encoding="utf-8"))
for st in ("jpsi","psi2s","ups1s"):
    r = d["resonances"][st]
    print(st, "n_eff_pass", r.get("n_eff_pass"), "blocked", r.get("blocked_bins"), "target", r.get("n_eff_target"))
    for b,s in enumerate(r["i_pt_bins_onium_frame"]):
        print("   bin", b, "None?", s is None, "neff", None if s is None else s.get("neff"), "n", None if s is None else s.get("n"))
print("z keys pre/post/ref:", {k: d["z"][k] for k in ("pre","post","ref")})
print("ks_post", d["z"]["ks_post_vs_ref"], "ks_pre", d["z"].get("ks_pre_vs_ref"))
print("median_shift", d["z"]["median_shift_post_minus_ref"], "sigma68_ratio", d["z"]["sigma68_ratio_post_over_ref"])
print("window", d["z"]["window"])
print("m_pre_sample", d["z"]["m_pre_sample"], "ref_path", d["z"]["ref_path"])

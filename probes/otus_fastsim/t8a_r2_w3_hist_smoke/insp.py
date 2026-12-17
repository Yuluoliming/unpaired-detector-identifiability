
import json
p = r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify\T8a-r2\W3_upsilon_full.json"
d = json.load(open(p, encoding="utf-8"))
c = d["cells"]["e0_p2"]
for var in ("pred_plain", "pred_massratio"):
    q = c[var]
    print(var, "conv", q["converged"], "chi2/ndf", round(q["chi2_ndf"],3), "sigma0_best", q["sigma0_best"], "bound", q["at_bound"])
    print("   ", {k: round(v,5) for k,v in q["params"].items()})
print("yields counts", c["yields_counts"])
print("bkg", c["background_params"])

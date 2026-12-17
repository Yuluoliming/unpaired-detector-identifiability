
import json, os, hashlib, numpy as np
p = r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify\T8a\U3_kernel.json"
d = json.load(open(p, encoding="utf-8"))
print("json size", os.path.getsize(p))
print("blocked_bins:", json.dumps(d["blocked_bins"], ensure_ascii=False))
print("blocked_bins_basis:", d["blocked_bins_basis"][:120], "...")
for st in ("jpsi","psi2s","ups1s"):
    r = d["resonances"][st]
    print(st, "n_eff", [None if v is None else round(v,1) for v in r["n_eff"]], "pass", r["n_eff_pass"], "blocked", r["blocked_bins"])
for st in ("jpsi","psi2s","ups1s"):
    for e in d["resonances"][st]["n_eff_provenance"]:
        print(st, e["bin"], "n", e["n_entries"], "sumw %.1f" % e["sumw"], "neff %.1f" % e["n_eff"],
              "| a", e["n_entries_from_a"], "%.1f" % e["sum_w_from_a"], "%.1f" % e["n_eff_from_a"],
              "| b", e["n_entries_from_b"], "%.1f" % e["sum_w_from_b"], "%.1f" % e["n_eff_from_b"])
kf = d["kernel_file"]
print("kernel_file:", json.dumps({k: kf[k] for k in ("path","sha256","size","states")}, ensure_ascii=False))

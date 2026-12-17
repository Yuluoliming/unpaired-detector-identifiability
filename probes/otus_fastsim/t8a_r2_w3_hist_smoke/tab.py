
# -*- coding: utf-8 -*-
import json, sys
sys.stdout.reconfigure(encoding="utf-8")
p = r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify\T8a-r2\W3_upsilon_full.json"
d = json.load(open(p, encoding="utf-8"))
rows = d["cells"]
print("| cell | 数据 mu_1S (MeV) | 预测 mu_1S (MeV) | rel_mu (%) | 数据 sigma_1S (MeV) | 预测 sigma_1S (MeV) | rel_sigma (%) | V8 1S-only rel_sigma (%) | D20(4) (pp) |")
print("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
for k, v in rows.items():
    if not v["usable"]:
        continue
    q = v["pred_plain"]["params"]
    print("| %s | %.1f | %.1f | %+.3f | %.1f | %.1f | %+.3f | %.3f | %+.3f |" % (
        k, v["data"]["mu_MeV"], q["mu_1S"]*1e3, v["pred_plain"]["rel_mu_pct"],
        v["data"]["sigma_MeV"], q["sigma_1S"]*1e3, v["pred_plain"]["rel_sigma_pct"],
        v["v8_1S_only"]["rel_sigma_pct"], v["d20_item4_pp"]))
print()
print("summary", json.dumps(d["summary"], indent=1))
print("yields example e0_p2", rows["e0_p2"]["yields_counts"])
print("chi2/ndf pred_plain range", min(v["pred_plain"]["chi2_ndf"] for v in rows.values() if v["usable"]),
      max(v["pred_plain"]["chi2_ndf"] for v in rows.values() if v["usable"]))

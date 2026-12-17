
import json, numpy as np
p = json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/anchoring/summary.json"))["regions"]["jpsi"]["slices"]
rows = [(s["abseta"], s["apt"], s["usable"], 100*s["fit"]["sigma_err"]/s["fit"]["sigma"], s["n_window"]) for s in p]
print("cells", len(rows))
for lab, sel in (("all20", [r for r in rows]),
                 ("usable19", [r for r in rows if r[2]]),
                 ("pass16", [r for r in rows if r[2] and r[4] >= 20000])):
    v = sorted(r[3] for r in sel)
    print(lab, len(v), "median %.3f" % np.median(v), "mean %.3f" % np.mean(v), "min %.2f max %.2f" % (v[0], v[-1]))
print("unusable cells:", [(r[0], r[1], round(r[3],2)) for r in rows if not r[2]])

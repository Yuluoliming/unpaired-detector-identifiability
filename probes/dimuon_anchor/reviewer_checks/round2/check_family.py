"""Family vs network per cell, effect of the one failed-fit cell; pass counts per arm."""
import glob
import json
import math
import os
import random
import sys

R = sys.argv[1]
ml = os.path.join(R, "results", "ml")
fam = json.load(open(os.path.join(ml, "rochester_baseline.json")))
net = json.load(open(os.path.join(ml, "v26_meanlim", "hist_validation.json")))
rows = []
for reg, q in fam["regions"].items():
    if reg not in net["regions"]:
        continue
    nr = {(r["ieta"], r["ipt"]): r for r in net["regions"][reg]["rows"]}
    for b in q["per_bin"]:
        k = (b["ieta"], b["ipt"])
        if k in nr:
            insample = reg == "jpsi" and k[1] in (1, 2, 3)
            rows.append((reg, k, b["ratio"], nr[k]["ratio"], insample))
oos = [r for r in rows if not r[4]]
print("common cells", len(rows), "out of sample", len(oos))
for r in oos:
    print(f"  {r[0]:6s} {r[1]} family {r[2]:.3f} network {r[3]:.3f}")


def stats(sel, label):
    f = [math.log(x[2]) ** 2 for x in sel]; n = [math.log(x[3]) ** 2 for x in sel]
    mf, mn = sum(f) / len(f), sum(n) / len(n)
    d = [a - b for a, b in zip(n, f)]; obs = sum(d) / len(d)
    rnd = random.Random(1); hit = 0; T = 20000
    for _ in range(T):
        s = sum(x * rnd.choice((-1, 1)) for x in d) / len(d)
        if abs(s) >= abs(obs):
            hit += 1
    pf = sum(abs(x[2] - 1) <= .1 for x in sel); pn = sum(abs(x[3] - 1) <= .1 for x in sel)
    print(f"{label}: n={len(sel)} mean log^2 family {mf:.4f} network {mn:.4f} ratio {mn / mf:.1f}  delta {obs:.4f} sign-flip p {hit / T:.3f}  pass {pf} vs {pn}")


stats(oos, "all out-of-sample")
stats([r for r in oos if not (r[0] == "ups1s" and r[1] == (3, 2))], "drop Upsilon (3,2)")
big = (("ups1s", (3, 2)),)
print("share of network sum from Upsilon (3,2):", [round(math.log(r[3]) ** 2 / sum(math.log(x[3]) ** 2 for x in oos), 3) for r in oos if (r[0], r[1]) in big])

print("\npass counts and sha per arm")
for a in ("v26_meanlim", "v26_seed1", "v26_seed2", "v29_seed1", "v29_seed2", "v30_verify"):
    p = os.path.join(ml, a, "hist_validation.json")
    h = json.load(open(p)); n = sum(abs(r["ratio"] - 1) <= .1 for g in ("jpsi", "psi2s", "ups1s") for r in h["regions"][g]["rows"])
    print(f"  {a:14s} pass {n}  ckpt {h['checkpoint']} sha {h['ckpt_sha256'][:10]} rng {h.get('rng_seed')} sim {h.get('simulator_seed')} n_res {h['n_resample']}")

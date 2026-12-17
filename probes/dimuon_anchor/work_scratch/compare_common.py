import json, math
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
ARMS = {
    "v26": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v26_meanlim/hist_validation.json",
    "common-frozen": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v30_common/hist_validation.json",
    "common-ft": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v30_common_ft/hist_validation.json",
}
D = {}
for k, p in ARMS.items():
    j = json.loads((ROOT/p).read_text())
    rows = {}
    for reg in ("jpsi", "psi2s", "ups1s"):
        for r in j["regions"].get(reg, {}).get("rows", []):
            rows[(reg, r["ieta"], r["ipt"])] = r
    D[k] = rows
    print(k, j.get("overall_primary"))

for k, rows in D.items():
    print("\n", k)
    for reg in ("jpsi","psi2s","ups1s"):
        rr=[v for (r,i,p),v in rows.items() if r==reg]
        if not rr: continue
        dev=[abs(v["ratio"]-1) for v in rr]
        lr=[abs(math.log(v["ratio"])) for v in rr]
        print(f"  {reg:6s} n={len(rr):2d} pass={sum(x<=.10 for x in dev):2d} "
              f"median_ratio={sorted(v['ratio'] for v in rr)[len(rr)//2]:.3f} "
              f"med|log|={sorted(lr)[len(lr)//2]:.3f} maxdev={max(dev):.3f}")

common=set.intersection(*[set(r) for r in D.values()])
print("\ncommon cells",len(common))
for a,b in (("v26","common-frozen"),("v26","common-ft")):
    flips=[c for c in common if (abs(D[a][c]['ratio']-1)<=.1)!=(abs(D[b][c]['ratio']-1)<=.1)]
    print(a,b,"flips",len(flips))
    for c in sorted(flips): print("   ",c,D[a][c]['ratio'],D[b][c]['ratio'])

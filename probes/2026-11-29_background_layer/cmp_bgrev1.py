import json
mine = json.load(open("probes/2026-11-29_background_layer/bg_fitlayer.json"))
th = json.load(open("studies/BGREV1/numbers.json"))["resonances"]
rows, worst = [], []
for R in ("Z", "J"):
    for cell, blk in th[R]["cells"].items():
        m = mine[R][cell]["fit"]
        t = blk.get("fit", blk)
        for k in ("k0", "k1", "B", "t"):
            if k not in t:
                continue
            a, b = float(m[k]), float(t[k])
            d = abs(a - b) / max(abs(a), abs(b), 1e-30)
            rows.append((R, cell, k, a, b, d))
            if d > 1e-6:
                worst.append(rows[-1])
print("compared", len(rows), "values")
print("max relative diff", max(r[5] for r in rows))
for w in worst:
    print(w)

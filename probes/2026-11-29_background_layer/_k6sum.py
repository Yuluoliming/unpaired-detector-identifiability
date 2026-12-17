import json, os
HERE = os.path.dirname(os.path.abspath(__file__))
d = json.load(open(os.path.join(HERE, "bg_like_K6.json")))
rows = []
for res in ("Z", "J"):
    for c, v in d[res].items():
        if "ratio_diag" in v:
            rows.append((res, c, v["ratio_diag"]))
rs = [x for _, _, rr in rows for x in rr]
print("cells", len(rows), "min", round(min(rs), 4), "max", round(max(rs), 4))
for res, c, rr in rows:
    print(" ", res, c, [round(x, 3) for x in rr])

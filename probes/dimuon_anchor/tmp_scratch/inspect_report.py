import json, glob, os
for p in glob.glob(r"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fit_report_*.json") + glob.glob(r"D:/otus_program_data/dimuon_anchor/release_artifacts/models/*.json"):
    print("==", p, os.path.getsize(p))
    d = json.load(open(p))
    print("keys:", list(d.keys())[:30])
    for k in ("cells","closure","shape_cells","per_cell","report"):
        if k in d:
            v = d[k]
            print(k, "->", json.dumps(v)[:1500])

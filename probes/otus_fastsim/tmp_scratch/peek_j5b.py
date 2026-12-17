import json
from pathlib import Path
d = json.loads(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify\T7a\J5_prefix_vs_full.json").read_text(encoding="utf-8"))
print("summary:", json.dumps(d["summary"], indent=1)[:2500])
for name, rec in d["records"].items():
    print("\n==", name, "keys:", list(rec.keys()))
    for k in ("rows", "row_equality", "prefix_rows", "full_rows"):
        if k in rec:
            print(k, json.dumps(rec[k])[:600])
    if "bias" in rec:
        b = rec["bias"]
        print("bias keys:", list(b.keys())[:12])
        print(json.dumps(b, indent=1)[:1200])
    break

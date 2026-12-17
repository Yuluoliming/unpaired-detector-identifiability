
import json
p = r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results\anchoring\summary.json"
s = json.load(open(p, encoding="utf-8"))
print("top:", list(s))
print("selection:", s.get("selection"), "n_pairs:", s.get("n_pairs"))
reg = s["regions"]
print("regions:", list(reg))
for k, v in reg.items():
    print("---", k, "keys:", list(v))
    sl = v.get("slices", [])
    print("  n_slices:", len(sl))
    if sl:
        print("  slice0 keys:", list(sl[0]))
        print("  slice0:", json.dumps({kk: sl[0][kk] for kk in list(sl[0])[:14]}, ensure_ascii=False)[:600])
print("fit_errors:", str(s.get("fit_errors"))[:300])

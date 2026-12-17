import json
p = r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results\anchoring\summary.json"
with open(p) as f: s = json.load(f)
print("keys", list(s.keys()))
print("n_pairs", s.get("n_pairs"), "selection", s.get("selection"))
print("pt_edges", s.get("pt_edges"), "eta_edges", s.get("eta_edges"))
for k in ("jpsi","psi2s","ups1s"):
    r = s["regions"].get(k, {})
    print(k, "keys", list(r.keys()), "n_usable_slices", r.get("n_usable_slices"), "inclusive n_window", (r.get("inclusive") or {}).get("n_window"))
    sl = r.get("slices") or []
    print("  n slices", len(sl), "sum n_window", sum((x.get("n_window") or 0) for x in sl))
    for x in sl[:3]:
        print("   slice", x.get("ieta"), x.get("ipt"), x.get("abseta"), x.get("apt"), x.get("n_window"), (x.get("fit") or {}).get("mu"))

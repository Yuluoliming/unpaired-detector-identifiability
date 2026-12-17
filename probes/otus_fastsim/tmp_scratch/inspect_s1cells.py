
import json, statistics
d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7b/S1_caliber_effect.json",encoding="utf-8"))
cells=d["effect_val"]["cells"]
print("cell keys", sorted(cells[0]))
fr=[c.get("removed_fraction") for c in cells if c.get("removed_fraction") is not None]
print("removed fraction min/med/max", min(fr), statistics.median(fr), max(fr))
top=max(cells, key=lambda c: c.get("n_removed",0))
print("top removed cell", top.get("cell"), top.get("label"), top.get("n_B"), top.get("n_Bprime"), top.get("n_removed"), top.get("removed_fraction"))
topf=max(cells, key=lambda c: c.get("removed_fraction",0))
print("top fraction cell", topf.get("cell"), topf.get("label"), topf.get("n_B"), topf.get("n_removed"), topf.get("removed_fraction"))
for comp in ("r_k","d_eta","d_phi"):
    for key in ("delta_f3","delta_f5"):
        vals=[c[comp][key] for c in cells if c[comp].get(key) is not None]
        print(comp,key,"min",min(vals),"med",statistics.median(vals),"max",max(vals))
print("tails", json.dumps(d["effect_val"]["tails"], ensure_ascii=False))

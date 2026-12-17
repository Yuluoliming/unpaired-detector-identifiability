
import json, statistics
obj = json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7b/S1_caliber_effect.json", encoding="utf-8"))
ev = obj["effect_val"]
cells = ev["cells"]
fr = [c["removed_fraction"] for c in cells]
print("cell fraction min/median/max:", min(fr), statistics.median(fr), max(fr))
top = max(cells, key=lambda c: c["n_removed"])
print("top removed:", top["label"], top["N_B"], top["n_removed"], top["removed_fraction"])
print("n cells with 0 removed:", sum(1 for c in cells if c["n_removed"]==0))
# r_k delta f3 across cells
for comp in ["r_k","d_eta","d_phi"]:
    df3 = [c["components"][comp]["Bprime"]["f3"] - c["components"][comp]["B"]["f3"] for c in cells]
    df5 = [c["components"][comp]["Bprime"]["f5"] - c["components"][comp]["B"]["f5"] for c in cells]
    print(comp, "delta f3 min/med/max: %.3e %.3e %.3e" % (min(df3), statistics.median(df3), max(df3)),
          "| delta f5 min/med/max: %.3e %.3e %.3e" % (min(df5), statistics.median(df5), max(df5)))
print("dR boundary:", json.dumps(ev["dR_boundary"], ensure_ascii=False))
print("golden top keys:", list(obj["golden"]) if isinstance(obj["golden"], dict) else type(obj["golden"]))

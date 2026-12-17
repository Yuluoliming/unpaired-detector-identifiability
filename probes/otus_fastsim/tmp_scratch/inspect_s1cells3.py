
import json, statistics
d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7b/S1_caliber_effect.json",encoding="utf-8"))
cells=d["effect_val"]["cells"]
def rng(vals): return (min(vals), statistics.median(vals), max(vals))
for comp in ("r_k","d_eta","d_phi"):
    for key in ("delta_med","delta_sigma68","delta_f3","delta_f5"):
        vals=[c["components"][comp][key] for c in cells]
        print(f"{comp:6s} {key:14s} min={vals and min(vals):.6g} med={statistics.median(vals):.6g} max={max(vals):.6g}")
fr=[c["removed_fraction"] for c in cells]
print("removed_fraction min/med/max", min(fr), statistics.median(fr), max(fr))
print("n_removed sum", sum(c["n_removed"] for c in cells), "N_B sum", sum(c["N_B"] for c in cells), "N_Bprime sum", sum(c["N_Bprime"] for c in cells))

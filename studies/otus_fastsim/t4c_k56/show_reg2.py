
import json
d = json.load(open(r"C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/t4c_k56/regression_v1.json", encoding="utf-8"))
print("verdict", d["verdict"])
bad = []
for st, s in d["states"].items():
    for tier, t in s["tiers"].items():
        for r in t["comparison"]:
            if r["n_window_mine"] != r["n_window_g4"] or r["converged_mine"] != r["converged_g4"]:
                bad.append((st, tier, r["model"], r["side"], r["n_window_mine"], r["n_window_g4"], r["converged_mine"], r["converged_g4"]))
        m = t["mine"]
        print(st, tier, "nw", m["fits"]["modelA"]["noFSR"]["n_window"], m["fits"]["modelA"]["FSR"]["n_window"], "status", m["status"],
              "muA noFSR/FSR %.9f/%.9f" % (m["fits"]["modelA"]["noFSR"]["mu"], m["fits"]["modelA"]["FSR"]["mu"]))
print("n_window/converged mismatches:", bad)
print("n comparisons:", sum(len(t["comparison"]) for s in d["states"].values() for t in s["tiers"].values()))
